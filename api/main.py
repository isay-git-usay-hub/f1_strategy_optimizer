#!/usr/bin/env python3
"""
FastAPI REST API for F1 Strategy Optimizer with Enhanced Features.

This module provides HTTP endpoints for training, simulation, and strategy analysis
with improved type safety, async operations, and error handling.
"""

import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Callable, Coroutine
from contextlib import asynccontextmanager
import traceback

# Add the src directory to the path so we can import from f1_strategy_optimizer
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks, status, Request, Response
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator
import asyncio
import logging
from datetime import datetime
import uuid
import json
import threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from collections import defaultdict
import time

# Use absolute imports instead of relative imports
from f1_strategy_optimizer.config import config
from f1_strategy_optimizer.utils.logger import setup_logger
from f1_strategy_optimizer.utils.common import (
    retry_with_backoff, 
    CircuitBreaker, 
    PerformanceTimer,
    validate_circuit_name
)

# Setup logging
logger = setup_logger(__name__)

# Thread pool for CPU-bound operations
executor = ThreadPoolExecutor(max_workers=4)

# Request tracking for correlation
request_contexts: Dict[str, Dict[str, Any]] = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle."""
    # Startup
    logger.info("Starting F1 Strategy Optimizer API")
    yield
    # Shutdown
    logger.info("Shutting down F1 Strategy Optimizer API")
    executor.shutdown(wait=True)

# Initialize FastAPI app with lifespan management
app = FastAPI(
    title="F1 Strategy Optimizer API",
    description="RESTful API for F1 race strategy optimization using reinforcement learning",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Add middleware with enhanced security
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.api['cors_origins'],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["*"]  # Configure based on environment
)

# Custom middleware for request tracking
@app.middleware("http")
async def track_requests(request: Request, call_next: Callable) -> Response:
    """Track requests with correlation IDs."""
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    
    # Store request context
    request_contexts[request_id] = {
        "start_time": time.time(),
        "path": request.url.path,
        "method": request.method
    }
    
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        
        # Log request completion
        duration = time.time() - request_contexts[request_id]["start_time"]
        logger.info(f"Request {request_id} completed in {duration:.3f}s")
        
        return response
    finally:
        # Cleanup context after some time
        if request_id in request_contexts:
            del request_contexts[request_id]

# Security
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

# Use optional security when auth is not required
if config.api['auth_required']:
    security = HTTPBearer()
else:
    # Create a "fake" security that doesn't enforce authentication
    security = HTTPBearer(auto_error=False)

# Background task storage (in production, use Redis or database)
background_tasks_storage: Dict[str, Dict[str, Any]] = {}

# Add a lock for thread-safe updates
task_locks = {}
task_lock = threading.Lock()

def update_task_progress(task_id: str, progress: int, message: str = "", status: str = "running") -> None:
    """Update task progress in a thread-safe manner."""
    with task_lock:
        if task_id not in task_locks:
            task_locks[task_id] = threading.Lock()
    
    with task_locks[task_id]:
        if task_id in background_tasks_storage:
            background_tasks_storage[task_id]["progress"] = progress
            if message:
                background_tasks_storage[task_id]["message"] = message
            background_tasks_storage[task_id]["status"] = status
            background_tasks_storage[task_id]["updated_at"] = datetime.utcnow()

# Enhanced Pydantic models with validation
class TrainingRequest(BaseModel):
    """Training request with enhanced validation."""
    circuit: str = Field(..., description="Circuit name for training")
    episodes: int = Field(1000, ge=100, le=10000, description="Number of training episodes")
    algorithm: str = Field("PPO", description="RL algorithm to use")
    save_path: Optional[str] = Field(None, description="Path to save trained model")
    hyperparameters: Optional[Dict[str, Any]] = Field(None, description="Custom hyperparameters for training")
    priority: int = Field(default=5, ge=1, le=10, description="Training priority (1-10)")
    use_advanced: bool = Field(default=False, description="Use advanced ML modules if available")
    
    @validator('algorithm')
    def validate_algorithm(cls, v: str) -> str:
        """Validate algorithm name."""
        valid_algorithms = [
            "PPO", "A2C", "SAC", "TD3", "PPG", "IMPALA", "R2D2", 
            "DreamerV3", "DecisionTransformer", "MultiAgent", 
            "Hierarchical", "Transformer", "GNN", "PhysicsInformed",
            "HybridPhysics", "MixtureOfExperts", "AdvancedEnsemble"
        ]
        if v not in valid_algorithms:
            raise ValueError(f"Invalid algorithm: {v}. Must be one of {valid_algorithms}")
        return v
    
    @validator('circuit')
    def validate_circuit(cls, v: str) -> str:
        """Validate circuit name."""
        valid_circuits = list(config.circuits.keys())
        if not validate_circuit_name(v, valid_circuits):
            raise ValueError(f"Invalid circuit: {v}. Must be one of {valid_circuits}")
        return v.lower()
    
    @validator('hyperparameters')
    def validate_hyperparameters(cls, v: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Validate hyperparameter types."""
        if v is None:
            return v
        
        # Validate specific hyperparameter ranges
        if 'learning_rate' in v and not (0 < v['learning_rate'] <= 1):
            raise ValueError('learning_rate must be between 0 and 1')
        if 'gamma' in v and not (0 <= v['gamma'] <= 1):
            raise ValueError('gamma must be between 0 and 1')
        
        return v
    
    # Fix for Pydantic protected namespace warning
    model_config = {"protected_namespaces": ()}

class SimulationRequest(BaseModel):
    circuit: str = Field(..., description="Circuit name for simulation")
    weather: str = Field("dry", description="Weather scenario")
    episodes: int = Field(100, ge=10, le=1000, description="Number of races to simulate")
    model_path: Optional[str] = Field(None, description="Path to trained model")
    
    # Fix for Pydantic protected namespace warning
    model_config = {"protected_namespaces": ()}

class EvaluationRequest(BaseModel):
    circuit: Optional[str] = Field(None, description="Circuit for evaluation")
    episodes: int = Field(100, ge=10, le=500, description="Number of evaluation episodes")
    
    # Fix for Pydantic protected namespace warning
    model_config = {"protected_namespaces": ()}

class StrategyExtractionRequest(BaseModel):
    """Request model for strategy extraction."""
    circuit: str = Field(..., description="Circuit name for strategy extraction")
    model_path: Optional[str] = Field(None, description="Path to trained model (uses best if not specified)")
    num_simulations: int = Field(50, ge=10, le=200, description="Number of simulations for extraction")
    weather: str = Field("dry", description="Weather scenario")
    use_llm: bool = Field(False, description="Use LLM for enhanced insights")
    
    # Fix for Pydantic protected namespace warning
    model_config = {"protected_namespaces": ()}

class TrainingResponse(BaseModel):
    task_id: str
    status: str
    message: str
    started_at: datetime

class SimulationResponse(BaseModel):
    task_id: str
    status: str
    message: str

class HealthResponse(BaseModel):
    status: str
    timestamp: datetime
    version: str
    environment: str

class TaskStatusResponse(BaseModel):
    task_id: str
    type: str
    status: str
    user_id: str
    request: Dict[str, Any]
    started_at: datetime
    progress: int
    message: Optional[str] = None
    updated_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    failed_at: Optional[datetime] = None
    error: Optional[str] = None
    results_path: Optional[str] = None
    performance_metrics: Optional[Dict[str, Any]] = None
    results: Optional[Dict[str, Any]] = None
    
    # Fix for Pydantic protected namespace warning
    model_config = {"protected_namespaces": ()}


def run_training_sync(task_id: str, request, config_obj: Any) -> tuple:
    """Synchronous training function for executor."""
    from f1_strategy_optimizer.train_agent import F1AgentTrainer
    
    # Initialize trainer
    trainer = F1AgentTrainer(
        circuit=request.circuit,
        config_obj=config_obj
    )
    
    # Set progress callback
    def progress_callback(progress: float, message: str):
        update_task_progress(task_id, int(progress), message, "running")
    
    trainer.set_progress_callback(progress_callback)
    
    # Train the agent
    update_task_progress(task_id, 10, "Starting model training", "running")
    model, training_stats = trainer.train(
        algorithm=request.algorithm,
        total_timesteps=request.episodes * 50,  # Rough conversion
        hyperparameters=request.hyperparameters,
        use_advanced=getattr(request, 'use_advanced', False)
    )
    
    return model, training_stats


def run_simulation_sync(task_id: str, request: SimulationRequest, config_obj: Any) -> tuple:
    """Synchronous simulation function for executor."""
    from f1_strategy_optimizer.simulate import RaceSimulator
    
    # Initialize simulator
    simulator = RaceSimulator(
        circuit=request.circuit,
        weather_scenario=request.weather,
        config_obj=config_obj
    )
    
    # Load trained model if available
    if request.model_path and Path(request.model_path).exists():
        simulator.load_model(request.model_path)
        update_task_progress(task_id, 15, f"Loaded model from: {request.model_path}", "running")
    else:
        # Try to load the best model for this circuit
        if simulator.load_best_model_for_circuit(request.circuit):
            update_task_progress(task_id, 15, "Loaded best model for circuit", "running")
        else:
            update_task_progress(task_id, 15, "No trained model found. Using random policy.", "running")
    
    # Run simulations
    update_task_progress(task_id, 20, f"Running {request.episodes} race simulations", "running")
    results = simulator.run_simulation(request.episodes)
    
    return results


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
    request: Request = None
) -> Dict[str, Any]:
    """Get current authenticated user with request context."""
    user_info = {
        "user_id": "anonymous",
        "request_id": getattr(request.state, "request_id", None) if request else None
    }
    
    if not config.api.get('auth_required', False):
        return user_info

    # If auth is required but no credentials provided, raise 401
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Simple token validation (replace with proper implementation)
    token = credentials.credentials
    if len(token) < 10:  # Basic validation
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    user_info["user_id"] = f"user_{token[:8]}"
    return user_info

@app.get("/", tags=["Root"])
async def root() -> Dict[str, Any]:
    """Root endpoint with API information."""
    return {
        "message": "F1 Strategy Optimizer API",
        "version": "2.0.0",
        "docs": "/docs",
        "redoc": "/redoc",
        "health": "/health",
        "metrics": "/metrics" if config.monitoring.enable_metrics else None,
        "environment": config.environment.value
    }

@app.get("/circuits", tags=["Configuration"])
async def get_circuits() -> Dict[str, List[Dict[str, Any]]]:
    """Get list of supported circuits with details."""
    circuits_info = []
    for circuit_id, circuit_config in config.circuits.items():
        circuits_info.append({
            "id": circuit_id,
            "name": circuit_config.get('name', circuit_id),
            "length": circuit_config.get('length', 0),
            "laps": circuit_config.get('laps', 0),
            "characteristics": {
                "overtaking_difficulty": circuit_config.get('overtaking_difficulty', 0.5),
                "tire_wear_factor": circuit_config.get('tire_wear_factor', 1.0),
                "safety_car_probability": circuit_config.get('safety_car_probability', 0.15)
            }
        })
    return {"circuits": circuits_info}

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        timestamp=datetime.utcnow(),
        version="1.0.0",
        environment=config.environment.value
    )

@app.post("/train", response_model=TrainingResponse, tags=["Training"])
async def train_agent(
    request: TrainingRequest,
    background_tasks: BackgroundTasks,
    current_user: dict = Depends(get_current_user)
):
    """Start agent training."""
    task_id = str(uuid.uuid4())

    logger.info(f"Starting training task {task_id} for user {current_user['user_id']}")

    # Store task info
    background_tasks_info = {
        "task_id": task_id,
        "type": "training",
        "status": "started",
        "user_id": current_user["user_id"],
        "request": request.dict(),
        "started_at": datetime.utcnow(),
        "progress": 0,
        "message": "Task queued for execution"
    }
    background_tasks_storage[task_id] = background_tasks_info

    # Add background task to actually perform training
    background_tasks.add_task(perform_training, task_id, request, current_user["user_id"])
    
    return TrainingResponse(
        task_id=task_id,
        status="started",
        message="Training task started successfully",
        started_at=datetime.utcnow()
    )

@retry_with_backoff(exceptions=(Exception,))
async def perform_training(task_id: str, request: TrainingRequest, user_id: str) -> None:
    """Perform the actual training in the background with retry logic."""
    try:
        with PerformanceTimer(f"Training task {task_id}"):
            # Validate algorithm compatibility with environment
            # SAC and TD3 require continuous action spaces (Box), but our environment uses MultiDiscrete
            incompatible_algorithms = ["SAC", "TD3"]
            if request.algorithm in incompatible_algorithms:
                error_msg = f"Algorithm {request.algorithm} requires continuous action spaces but the F1 environment uses discrete actions. Please use PPO or A2C instead."
                logger.error(f"Training task {task_id} failed: {error_msg}")
                # Update task as failed
                with task_locks[task_id]:
                    background_tasks_storage[task_id]["status"] = "failed"
                    background_tasks_storage[task_id]["error"] = error_msg
                    background_tasks_storage[task_id]["failed_at"] = datetime.utcnow()
                    background_tasks_storage[task_id]["message"] = f"Training failed: {error_msg}"
                return
            
            # Update task status
            update_task_progress(task_id, 5, "Initializing training environment", "running")
            
            # Run training in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            model, training_stats = await loop.run_in_executor(
                executor,
                run_training_sync,
                task_id,
                request,
                config
            )
        
        # Save model
        update_task_progress(task_id, 95, "Saving trained model", "running")
        
        # Save model in circuit-specific directory with performance metrics in filename
        if request.save_path is None:
            # Create circuit-specific directory
            circuit_dir = config.models_dir / request.circuit
            circuit_dir.mkdir(exist_ok=True)
            
            # Extract performance metrics
            performance_metrics = training_stats.get("performance_metrics", {})
            mean_reward = performance_metrics.get("mean_reward", 0)
            win_rate = performance_metrics.get("win_rate", 0)
            
            # Convert metrics to percentages for filename
            accuracy_pct = round(abs(mean_reward) / 1000, 2)  # Simplified accuracy calculation
            f1_score = round(win_rate, 2)  # Using win rate as F1-score proxy
            
            # Create filename with performance metrics
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"model_{request.circuit}_acc_{accuracy_pct:.2f}_f1_{f1_score:.2f}_{timestamp}.zip"
            save_path = str(circuit_dir / filename)
        else:
            save_path = request.save_path
        
        # Ensure directory exists
        import os
        directory = os.path.dirname(save_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        
        # Create a trainer instance to save the model
        from f1_strategy_optimizer.train_agent import F1AgentTrainer
        trainer = F1AgentTrainer(
            circuit=request.circuit,
            config_obj=config
        )
        trainer.save_model(model, save_path, training_stats)
        
        # Update task as completed
        with task_locks[task_id]:
            background_tasks_storage[task_id]["status"] = "completed"
            background_tasks_storage[task_id]["progress"] = 100
            background_tasks_storage[task_id]["message"] = f"Training completed successfully. Model saved to: {save_path}"
            background_tasks_storage[task_id]["completed_at"] = datetime.utcnow()
            background_tasks_storage[task_id]["results"] = {
                "model_path": save_path,
                "training_stats": training_stats
            }
            
        logger.info(f"Training task {task_id} completed successfully")
        
    except Exception as e:
        logger.error(f"Training task {task_id} failed: {e}")
        # Update task as failed
        with task_locks[task_id]:
            background_tasks_storage[task_id]["status"] = "failed"
            background_tasks_storage[task_id]["error"] = str(e)
            background_tasks_storage[task_id]["failed_at"] = datetime.utcnow()
            background_tasks_storage[task_id]["message"] = f"Training failed: {str(e)}"

@app.post("/simulate", response_model=SimulationResponse, tags=["Simulation"])
async def simulate_races(
    request: SimulationRequest,
    background_tasks: BackgroundTasks,
    current_user: dict = Depends(get_current_user)
):
    """Start race simulation."""
    task_id = str(uuid.uuid4())

    logger.info(f"Starting simulation task {task_id} for user {current_user['user_id']}")

    # Store task info
    background_tasks_info = {
        "task_id": task_id,
        "type": "simulation",
        "status": "started",
        "user_id": current_user["user_id"],
        "request": request.dict(),
        "started_at": datetime.utcnow(),
        "progress": 0,
        "message": "Task queued for execution"
    }
    background_tasks_storage[task_id] = background_tasks_info

    # Add background task to actually perform simulation
    background_tasks.add_task(perform_simulation, task_id, request, current_user["user_id"])
    
    return SimulationResponse(
        task_id=task_id,
        status="started",
        message="Simulation task started successfully"
    )

@retry_with_backoff(exceptions=(Exception,))
async def perform_simulation(task_id: str, request: SimulationRequest, user_id: str) -> None:
    """Perform the actual simulation in the background with retry logic."""
    try:
        with PerformanceTimer(f"Simulation task {task_id}"):
            # Update task status
            update_task_progress(task_id, 5, "Initializing simulation environment", "running")
            
            # Import simulation module
            from f1_strategy_optimizer.simulate import RaceSimulator
            
            # Initialize simulator
            simulator = RaceSimulator(
                circuit=request.circuit,
                weather_scenario=request.weather,
                config_obj=config
            )
            
            # Load trained model if available
            if request.model_path and Path(request.model_path).exists():
                simulator.load_model(request.model_path)
                update_task_progress(task_id, 15, f"Loaded model from: {request.model_path}", "running")
            else:
                # Try to load the best model for this circuit
                if simulator.load_best_model_for_circuit(request.circuit):
                    update_task_progress(task_id, 15, "Loaded best model for circuit", "running")
                else:
                    update_task_progress(task_id, 15, "No trained model found. Using random policy for simulation.", "running")

            # Run simulations
            update_task_progress(task_id, 20, f"Running {request.episodes} race simulations", "running")
            results = simulator.run_simulation(request.episodes)
            
            # Save results
            update_task_progress(task_id, 90, "Saving simulation results", "running")
            results_path = config.results_dir / f"simulation_{request.circuit}_{request.weather}_{request.episodes}.pkl"
            simulator.save_results(results, str(results_path))
            
            # Calculate performance metrics
            positions = [r['final_position'] for r in results]
            rewards = [r['total_reward'] for r in results]
            pit_stops = [r['pit_stops'] for r in results]
            
            # Calculate position distribution
            position_counts = {}
            for pos in positions:
                position_counts[str(pos)] = position_counts.get(str(pos), 0) + 1
            
            # Calculate additional statistics
            position_std = float(np.std(positions)) if positions else 0
            reward_std = float(np.std(rewards)) if rewards else 0
            pit_stops_std = float(np.std(pit_stops)) if pit_stops else 0
            
            # Calculate top performances
            best_position = min(positions) if positions else 20
            worst_position = max(positions) if positions else 1
            best_reward = max(rewards) if rewards else 0
            worst_reward = min(rewards) if rewards else 0
            
            performance_metrics = {
                'avg_position': float(sum(positions) / len(positions)) if positions else 0,
                'win_rate': float(sum(1 for p in positions if p == 1) / len(positions)) if positions else 0,
                'podium_rate': float(sum(1 for p in positions if p <= 3) / len(positions)) if positions else 0,
                'avg_reward': float(sum(rewards) / len(rewards)) if rewards else 0,
                'avg_pit_stops': float(sum(pit_stops) / len(pit_stops)) if pit_stops else 0,
                # Additional detailed metrics
                'position_std': position_std,
                'reward_std': reward_std,
                'pit_stops_std': pit_stops_std,
                'best_position': best_position,
                'worst_position': worst_position,
                'best_reward': best_reward,
                'worst_reward': worst_reward,
                'position_counts': position_counts,
                'total_episodes': len(results)
            }
            
            # Update task as completed
            with task_locks[task_id]:
                background_tasks_storage[task_id]["status"] = "completed"
                background_tasks_storage[task_id]["progress"] = 100
                background_tasks_storage[task_id]["message"] = f"Simulation completed successfully. Results saved to: {results_path}"
                background_tasks_storage[task_id]["completed_at"] = datetime.utcnow()
                background_tasks_storage[task_id]["results_path"] = str(results_path)
                background_tasks_storage[task_id]["performance_metrics"] = performance_metrics
                
            logger.info(f"Simulation task {task_id} completed successfully")
        
    except Exception as e:
        logger.error(f"Simulation task {task_id} failed: {e}")
        # Update task as failed
        with task_locks[task_id]:
            background_tasks_storage[task_id]["status"] = "failed"
            background_tasks_storage[task_id]["error"] = str(e)
            background_tasks_storage[task_id]["failed_at"] = datetime.utcnow()
            background_tasks_storage[task_id]["message"] = f"Simulation failed: {str(e)}"

@app.get("/tasks/{task_id}", response_model=TaskStatusResponse, tags=["Tasks"])
async def get_task_status(task_id: str) -> TaskStatusResponse:
    """Get the status of a background task."""
    if task_id not in background_tasks_storage:
        raise HTTPException(status_code=404, detail="Task not found")
    
    task_info = background_tasks_storage[task_id]
    
    # Return task status
    return TaskStatusResponse(**task_info)


@app.get("/tasks", tags=["Tasks"])
async def list_tasks(
    status: Optional[str] = None,
    user_id: Optional[str] = None,
    limit: int = 100
) -> Dict[str, List[Dict[str, Any]]]:
    """List all tasks with optional filtering."""
    tasks = list(background_tasks_storage.values())
    
    # Filter by status if provided
    if status:
        tasks = [t for t in tasks if t.get('status') == status]
    
    # Filter by user if provided
    if user_id:
        tasks = [t for t in tasks if t.get('user_id') == user_id]
    
    # Sort by start time (newest first)
    tasks.sort(key=lambda x: x.get('started_at', datetime.min), reverse=True)
    
    # Limit results
    tasks = tasks[:limit]
    
    return {"tasks": tasks}


@app.delete("/tasks/{task_id}", tags=["Tasks"])
async def cancel_task(
    task_id: str,
    current_user: dict = Depends(get_current_user)
) -> Dict[str, str]:
    """Cancel a running task."""
    if task_id not in background_tasks_storage:
        raise HTTPException(status_code=404, detail="Task not found")
    
    task_info = background_tasks_storage[task_id]
    
    # Check if user owns the task
    if task_info.get('user_id') != current_user['user_id'] and current_user['user_id'] != 'admin':
        raise HTTPException(status_code=403, detail="Not authorized to cancel this task")
    
    # Update task status
    with task_locks.get(task_id, threading.Lock()):
        background_tasks_storage[task_id]['status'] = 'cancelled'
        background_tasks_storage[task_id]['message'] = 'Task cancelled by user'
        background_tasks_storage[task_id]['updated_at'] = datetime.utcnow()
    
    return {"message": f"Task {task_id} cancelled successfully"}


@app.post("/extract_strategy", tags=["Strategy"])
async def extract_strategy(
    request: StrategyExtractionRequest,
    current_user: dict = Depends(get_current_user)
) -> Dict[str, Any]:
    """Extract optimal strategy from trained model."""
    try:
        logger.info(f"Strategy extraction requested for circuit: {request.circuit}")
        
        # Find model path if not specified
        model_path = request.model_path
        if not model_path:
            # Try to find best model for circuit
            circuit_dir = config.models_dir / request.circuit
            if circuit_dir.exists():
                models = list(circuit_dir.glob("*.zip"))
                if models:
                    # Sort by modification time to get most recent
                    models.sort(key=lambda x: x.stat().st_mtime, reverse=True)
                    model_path = str(models[0])
                    logger.info(f"Using best available model: {model_path}")
        
        if not model_path or not Path(model_path).exists():
            logger.warning(f"No model found for circuit {request.circuit}")
            # Return baseline strategy
            return {
                "status": "success",
                "source": "baseline",
                "strategy": generate_baseline_strategy(request.circuit, request.weather),
                "message": "No trained model found. Using baseline strategy."
            }
        
        # Extract strategy using trained model
        from f1_strategy_optimizer.strategy_extractor import StrategyExtractor
        
        extractor = StrategyExtractor(config)
        strategy = extractor.extract_strategy_from_model(
            model_path=model_path,
            circuit=request.circuit,
            num_simulations=request.num_simulations
        )
        
        # Generate strategy report
        strategy_report = extractor.generate_strategy_report(strategy, request.circuit)
        
        # Enhance with LLM if requested
        if request.use_llm:
            strategy_report = await enhance_strategy_with_llm(strategy_report, request.circuit)
        
        return {
            "status": "success",
            "source": "model",
            "model_path": model_path,
            "strategy": strategy_report,
            "metrics": {
                "expected_position": strategy.expected_position,
                "win_probability": strategy.win_probability,
                "podium_probability": strategy.podium_probability,
                "num_stops": strategy.num_stops,
                "risk_level": strategy.risk_level
            }
        }
        
    except Exception as e:
        logger.error(f"Strategy extraction failed: {e}")
        return {
            "status": "error",
            "message": str(e),
            "strategy": generate_baseline_strategy(request.circuit, request.weather)
        }

def generate_baseline_strategy(circuit: str, weather: str) -> str:
    """Generate baseline strategy when no model is available."""
    strategies = {
        "silverstone": {
            "dry": "2-stop: Medium → Hard → Medium (Lap 20, 40)",
            "wet": "3-stop: Intermediate → Intermediate → Soft → Medium"
        },
        "monaco": {
            "dry": "1-stop: Soft → Hard (Lap 28)",
            "wet": "2-stop: Intermediate → Intermediate → Soft"
        }
    }
    
    circuit_strategies = strategies.get(circuit, strategies["silverstone"])
    return circuit_strategies.get(weather, circuit_strategies["dry"])

async def enhance_strategy_with_llm(strategy_report: str, circuit: str) -> str:
    """Enhance strategy report with LLM insights."""
    try:
        # Check if Ollama is available
        import aiohttp
        async with aiohttp.ClientSession() as session:
            # First, check which models are available
            available_models = []
            try:
                async with session.get("http://localhost:11434/api/tags") as resp:
                    if resp.status == 200:
                        tags_data = await resp.json()
                        available_models = [model['name'] for model in tags_data.get('models', [])]
            except:
                pass
            
            # Select best available model (prefer smaller, faster models for quick responses)
            model_preferences = [
                "llama3.2:1b",   # Fastest, smallest
                "qwen2.5:3b",    # Good balance
                "llama3.2:3b",   # Good quality
                "phi3:mini",     # Fast alternative
                "llama3.1:8b",   # Larger, better quality
                "qwen2.5:7b"     # Alternative large model
            ]
            
            selected_model = "llama3.2:1b"  # Default
            for preferred in model_preferences:
                if preferred in available_models:
                    selected_model = preferred
                    break
            
            logger.info(f"Using Ollama model: {selected_model}")
            
            # Create focused prompt for F1 strategy insights
            prompt = f"""You are an F1 strategy engineer. Analyze this race strategy for {circuit}.

Strategy Summary:
{strategy_report[:1000]}  # Limit context for faster response

Provide exactly 3 brief, actionable insights (2-3 sentences each):
1. Main strategic advantage
2. Key risk to watch
3. Execution tip

Keep response under 200 words total."""
            
            # Try to connect to Ollama API
            async with session.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": selected_model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.7,
                        "top_p": 0.9,
                        "num_predict": 250  # Limit response length
                    }
                },
                timeout=aiohttp.ClientTimeout(total=30)  # 30 second timeout
            ) as response:
                if response.status == 200:
                    result = await response.json()
                    llm_insights = result.get("response", "")
                    
                    if llm_insights:
                        # Format and append LLM insights to strategy report
                        strategy_report += f"\n\n## 🤖 AI Assistant Insights\n\n{llm_insights}"
                        strategy_report += f"\n\n*Enhanced with {selected_model} via Ollama*"
                else:
                    logger.warning(f"Ollama API returned status {response.status}")
                    
    except aiohttp.ClientError as e:
        logger.warning(f"Ollama connection failed: {e}")
    except Exception as e:
        logger.warning(f"LLM enhancement failed: {e}")
    
    return strategy_report

@app.get("/metrics", tags=["Monitoring"])
async def get_metrics() -> Dict[str, Any]:
    """Get current API metrics."""
    active_tasks = sum(1 for t in background_tasks_storage.values() if t.get('status') == 'running')
    completed_tasks = sum(1 for t in background_tasks_storage.values() if t.get('status') == 'completed')
    failed_tasks = sum(1 for t in background_tasks_storage.values() if t.get('status') == 'failed')
    
    return {
        "metrics": {
            "active_tasks": active_tasks,
            "completed_tasks": completed_tasks,
            "failed_tasks": failed_tasks,
            "total_tasks": len(background_tasks_storage),
            "active_requests": len(request_contexts),
            "uptime_seconds": time.time() - app.state.start_time if hasattr(app.state, 'start_time') else 0
        }
    }


# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Handle all unhandled exceptions."""
    request_id = getattr(request.state, "request_id", "unknown")
    
    # Log the full exception
    logger.error(f"Unhandled exception in request {request_id}: {exc}\n{traceback.format_exc()}")
    
    # Return generic error response (don't expose internal details in production)
    if config.environment == "production":
        return JSONResponse(
            status_code=500,
            content={
                "detail": "An internal error occurred",
                "request_id": request_id
            }
        )
    else:
        return JSONResponse(
            status_code=500,
            content={
                "detail": str(exc),
                "type": type(exc).__name__,
                "request_id": request_id,
                "traceback": traceback.format_exc() if config.environment == "development" else None
            }
        )
