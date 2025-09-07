"""
Common utilities for F1 Strategy Optimizer.

This module provides shared functionality to reduce code duplication across the project.
"""

import functools
import time
import logging
from typing import Any, Callable, Dict, Optional, Type, TypeVar, Union
from pathlib import Path
import asyncio
from contextlib import contextmanager
import redis
from stable_baselines3 import PPO, A2C, SAC, TD3
from stable_baselines3.common.base_class import BaseAlgorithm

from ..utils.logger import setup_logger

logger = setup_logger(__name__)

T = TypeVar('T')
ModelType = Union[PPO, A2C, SAC, TD3]


class RetryConfig:
    """Configuration for retry logic."""
    def __init__(
        self,
        max_attempts: int = 3,
        initial_delay: float = 1.0,
        max_delay: float = 60.0,
        exponential_base: float = 2.0,
        jitter: bool = True
    ):
        self.max_attempts = max_attempts
        self.initial_delay = initial_delay
        self.max_delay = max_delay
        self.exponential_base = exponential_base
        self.jitter = jitter


def retry_with_backoff(
    func: Optional[Callable] = None,
    *,
    config: Optional[RetryConfig] = None,
    exceptions: tuple = (Exception,)
) -> Callable:
    """
    Decorator for retry logic with exponential backoff.
    
    Args:
        func: Function to decorate
        config: Retry configuration
        exceptions: Tuple of exceptions to catch
        
    Returns:
        Decorated function
    """
    if config is None:
        config = RetryConfig()
    
    def decorator(f: Callable) -> Callable:
        @functools.wraps(f)
        def sync_wrapper(*args, **kwargs):
            last_exception = None
            
            for attempt in range(config.max_attempts):
                try:
                    return f(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt < config.max_attempts - 1:
                        delay = min(
                            config.initial_delay * (config.exponential_base ** attempt),
                            config.max_delay
                        )
                        
                        if config.jitter:
                            import random
                            delay *= (0.5 + random.random())
                        
                        logger.warning(
                            f"Attempt {attempt + 1}/{config.max_attempts} failed for {f.__name__}: {e}. "
                            f"Retrying in {delay:.2f} seconds..."
                        )
                        time.sleep(delay)
                    else:
                        logger.error(f"All {config.max_attempts} attempts failed for {f.__name__}")
            
            raise last_exception
        
        @functools.wraps(f)
        async def async_wrapper(*args, **kwargs):
            last_exception = None
            
            for attempt in range(config.max_attempts):
                try:
                    return await f(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt < config.max_attempts - 1:
                        delay = min(
                            config.initial_delay * (config.exponential_base ** attempt),
                            config.max_delay
                        )
                        
                        if config.jitter:
                            import random
                            delay *= (0.5 + random.random())
                        
                        logger.warning(
                            f"Attempt {attempt + 1}/{config.max_attempts} failed for {f.__name__}: {e}. "
                            f"Retrying in {delay:.2f} seconds..."
                        )
                        await asyncio.sleep(delay)
                    else:
                        logger.error(f"All {config.max_attempts} attempts failed for {f.__name__}")
            
            raise last_exception
        
        # Return appropriate wrapper based on function type
        if asyncio.iscoroutinefunction(f):
            return async_wrapper
        else:
            return sync_wrapper
    
    if func is None:
        return decorator
    return decorator(func)


def load_model_smart(model_path: str) -> Optional[BaseAlgorithm]:
    """
    Smart model loading with algorithm detection.
    
    Args:
        model_path: Path to the model file
        
    Returns:
        Loaded model or None if failed
    """
    try:
        # Determine algorithm from path or filename
        model_path_lower = model_path.lower()
        
        algorithm_map = {
            'ppo': PPO,
            'a2c': A2C,
            'sac': SAC,
            'td3': TD3
        }
        
        model_class = None
        for algo_name, algo_class in algorithm_map.items():
            if algo_name in model_path_lower:
                model_class = algo_class
                break
        
        if model_class is None:
            # Try to load metadata if available
            metadata_path = Path(model_path).with_suffix('.metadata.json')
            if metadata_path.exists():
                import json
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                    algo_name = metadata.get('algorithm', 'ppo').lower()
                    model_class = algorithm_map.get(algo_name, PPO)
            else:
                # Default to PPO
                model_class = PPO
        
        # Load model
        model = model_class.load(model_path)
        logger.info(f"Successfully loaded {model_class.__name__} model from: {model_path}")
        return model
        
    except Exception as e:
        logger.error(f"Failed to load model from {model_path}: {e}")
        return None


@contextmanager
def redis_connection(
    host: str = 'localhost',
    port: int = 6379,
    db: int = 0,
    decode_responses: bool = True,
    **kwargs
):
    """
    Context manager for Redis connections with proper cleanup.
    
    Args:
        host: Redis host
        port: Redis port
        db: Redis database number
        decode_responses: Whether to decode responses
        **kwargs: Additional Redis client arguments
        
    Yields:
        Redis client
    """
    client = None
    try:
        client = redis.Redis(
            host=host,
            port=port,
            db=db,
            decode_responses=decode_responses,
            **kwargs
        )
        # Test connection
        client.ping()
        yield client
    except redis.ConnectionError as e:
        logger.error(f"Failed to connect to Redis: {e}")
        raise
    finally:
        if client:
            client.close()


class CircuitBreaker:
    """
    Circuit breaker pattern implementation for fault tolerance.
    """
    
    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 60.0,
        expected_exception: Type[Exception] = Exception
    ):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.expected_exception = expected_exception
        self.failure_count = 0
        self.last_failure_time = None
        self.state = 'CLOSED'  # CLOSED, OPEN, HALF_OPEN
    
    def __call__(self, func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if self.state == 'OPEN':
                if time.time() - self.last_failure_time > self.recovery_timeout:
                    self.state = 'HALF_OPEN'
                else:
                    raise Exception(f"Circuit breaker is OPEN for {func.__name__}")
            
            try:
                result = func(*args, **kwargs)
                if self.state == 'HALF_OPEN':
                    self.state = 'CLOSED'
                    self.failure_count = 0
                return result
            except self.expected_exception as e:
                self.failure_count += 1
                self.last_failure_time = time.time()
                
                if self.failure_count >= self.failure_threshold:
                    self.state = 'OPEN'
                    logger.error(f"Circuit breaker opened for {func.__name__}")
                
                raise e
        
        return wrapper


def validate_circuit_name(circuit: str, valid_circuits: list) -> bool:
    """
    Validate circuit name against known circuits.
    
    Args:
        circuit: Circuit name to validate
        valid_circuits: List of valid circuit names
        
    Returns:
        True if valid, False otherwise
    """
    return circuit.lower() in [c.lower() for c in valid_circuits]


def calculate_performance_score(
    position: float,
    podium_rate: float,
    consistency: float,
    dnf_rate: float
) -> float:
    """
    Calculate overall performance score for a model.
    
    Args:
        position: Average finishing position
        podium_rate: Rate of podium finishes
        consistency: Consistency score (0-1)
        dnf_rate: Did not finish rate
        
    Returns:
        Performance score (0-100)
    """
    # Normalize position (1-20 to 0-1 scale, inverted)
    position_score = max(0, (21 - position) / 20)
    
    # Calculate weighted score
    score = (
        position_score * 0.3 +
        podium_rate * 0.3 +
        consistency * 0.2 +
        (1 - dnf_rate) * 0.2
    ) * 100
    
    return min(100, max(0, score))


def format_duration(seconds: float) -> str:
    """
    Format duration in seconds to human-readable string.
    
    Args:
        seconds: Duration in seconds
        
    Returns:
        Formatted string (e.g., "2h 15m 30s")
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    parts = []
    if hours > 0:
        parts.append(f"{hours}h")
    if minutes > 0:
        parts.append(f"{minutes}m")
    if secs > 0 or not parts:
        parts.append(f"{secs}s")
    
    return " ".join(parts)


class PerformanceTimer:
    """Context manager for timing code execution."""
    
    def __init__(self, name: str = "Operation"):
        self.name = name
        self.start_time = None
        self.end_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, *args):
        self.end_time = time.time()
        duration = self.end_time - self.start_time
        logger.info(f"{self.name} took {format_duration(duration)}")
    
    @property
    def elapsed(self) -> float:
        if self.start_time is None:
            return 0
        end = self.end_time or time.time()
        return end - self.start_time
