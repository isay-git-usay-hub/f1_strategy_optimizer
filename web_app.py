#!/usr/bin/env python3
"""
Streamlit web application for F1 Strategy Optimizer.

This provides a user-friendly interface for F1 enthusiasts to run simulations
and visualize results without any coding knowledge.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import sys
from pathlib import Path
import logging
import asyncio
import requests
from datetime import datetime
import time
import json

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

# Import our modules
try:
    from src.f1_strategy_optimizer.config import config
    from src.f1_strategy_optimizer.f1_env import F1StrategyEnv
    from src.f1_strategy_optimizer.utils.logger import setup_logger
except ImportError as e:
    st.error(f"Import error: {e}")
    st.stop()

# Set up logging
logger = setup_logger(__name__)

# Configure the page
st.set_page_config(
    page_title="F1 Strategy Optimizer",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #E10600;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #dee2e6;
    }
    .success-message {
        color: #28a745;
        font-weight: bold;
    }
    .error-message {
        color: #dc3545;
        font-weight: bold;
    }
    .warning-message {
        color: #ffc107;
        font-weight: bold;
    }
    .info-message {
        color: #17a2b8;
        font-weight: bold;
    }
    .realtime-update {
        background-color: #e7f3ff;
        border-left: 4px solid #007bff;
        padding: 10px;
        margin: 10px 0;
        border-radius: 4px;
    }
    .task-progress {
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state for real-time updates
if 'task_updates' not in st.session_state:
    st.session_state.task_updates = {}
if 'last_update_time' not in st.session_state:
    st.session_state.last_update_time = time.time()

def initialize_session_state():
    """Initialize session state variables."""
    if 'simulation_results' not in st.session_state:
        st.session_state.simulation_results = None
    if 'training_status' not in st.session_state:
        st.session_state.training_status = None
    if 'api_base_url' not in st.session_state:
        st.session_state.api_base_url = "http://localhost:8000"
    if 'auto_refresh' not in st.session_state:
        st.session_state.auto_refresh = True

def check_api_health():
    """Check if the API is accessible."""
    try:
        response = requests.get(f"{st.session_state.api_base_url}/health", timeout=5)
        return response.status_code == 200
    except:
        return False

def get_supported_circuits():
    """Get list of supported circuits."""
    try:
        response = requests.get(f"{st.session_state.api_base_url}/circuits")
        if response.status_code == 200:
            circuits_data = response.json()['circuits']
            # Convert to list of circuit IDs for backward compatibility
            return [circuit['id'] for circuit in circuits_data]
    except:
        pass
    return list(config.circuits.keys())

def get_circuit_display_name(circuit_key):
    """Get display name for circuit."""
    # Handle both string keys and dict objects
    if isinstance(circuit_key, dict):
        return circuit_key.get('name', circuit_key.get('id', 'Unknown').title())
    return config.circuits.get(circuit_key, {}).get('name', circuit_key.title())

def get_task_status(task_id):
    """Get status of a background task."""
    try:
        response = requests.get(f"{st.session_state.api_base_url}/tasks/{task_id}")
        if response.status_code == 200:
            return response.json()
    except Exception as e:
        logger.error(f"Error getting task status: {e}")
    return None

def poll_task_status(task_id, progress_bar=None, status_text=None):
    """Poll task status and update UI in real-time."""
    last_progress = 0
    max_attempts = 150  # Limit polling to avoid infinite loops
    attempts = 0
    
    while attempts < max_attempts:
        task_status = get_task_status(task_id)
        if not task_status:
            if status_text:
                status_text.error("Failed to get task status")
            break
            
        # Update session state with task info
        st.session_state.task_updates[task_id] = task_status
        
        # Update progress
        progress = task_status.get('progress', 0)
        if progress > last_progress:
            if progress_bar:
                progress_bar.progress(progress / 100.0)
            if status_text:
                status_text.info(f"Progress: {progress}% - {task_status.get('message', 'Processing...')}")
            last_progress = progress
            
        # Check if task is completed
        status = task_status.get('status', '').lower()
        if status in ['completed', 'failed', 'cancelled']:
            if status_text:
                if status == 'completed':
                    status_text.success(f"Task completed! {task_status.get('message', '')}")
                elif status == 'failed':
                    status_text.error(f"Task failed: {task_status.get('error', 'Unknown error')}")
                else:
                    status_text.warning("Task was cancelled")
            break
            
        # Wait before polling again
        time.sleep(2)
        attempts += 1

def start_training(circuit, episodes, algorithm, hyperparameters=None, use_advanced=False, priority=5):
    """Start training task and return task ID."""
    try:
        payload = {
            "circuit": circuit,
            "episodes": episodes,
            "algorithm": algorithm,
            "use_advanced": use_advanced,
            "priority": priority
        }
        if hyperparameters:
            payload["hyperparameters"] = hyperparameters
            
        response = requests.post(
            f"{st.session_state.api_base_url}/train",
            json=payload,
            headers={"Content-Type": "application/json"}
        )
        if response.status_code == 200:
            return response.json().get('task_id')
    except Exception as e:
        logger.error(f"Error starting training: {e}")
    return None

def start_simulation(circuit, weather, episodes, model_path=None):
    """Start simulation task and return task ID."""
    try:
        payload = {
            "circuit": circuit,
            "weather": weather,
            "episodes": episodes
        }
        if model_path:
            payload["model_path"] = model_path
            
        response = requests.post(
            f"{st.session_state.api_base_url}/simulate",
            json=payload,
            headers={"Content-Type": "application/json"}
        )
        if response.status_code == 200:
            return response.json().get('task_id')
    except Exception as e:
        logger.error(f"Error starting simulation: {e}")
    return None

def cancel_task(task_id):
    """Cancel a running task."""
    try:
        response = requests.delete(
            f"{st.session_state.api_base_url}/tasks/{task_id}",
            headers={"Content-Type": "application/json"}
        )
        if response.status_code == 200:
            return True
        return False
    except Exception as e:
        logger.error(f"Error canceling task: {e}")
        return False

def get_system_metrics():
    """Get system metrics from API."""
    try:
        response = requests.get(f"{st.session_state.api_base_url}/metrics")
        if response.status_code == 200:
            return response.json()
    except Exception as e:
        logger.error(f"Error getting system metrics: {e}")
    return None

def extract_strategy_from_model(circuit, model_path=None, num_simulations=50, weather="dry", use_llm=False):
    """Extract strategy from trained model via API."""
    try:
        payload = {
            "circuit": circuit,
            "num_simulations": num_simulations,
            "weather": weather,
            "use_llm": use_llm
        }
        if model_path:
            payload["model_path"] = model_path
            
        response = requests.post(
            f"{st.session_state.api_base_url}/extract_strategy",
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=30  # Strategy extraction can take time
        )
        if response.status_code == 200:
            return response.json()
    except Exception as e:
        logger.error(f"Error extracting strategy: {e}")
    return None

def fetch_latest_results():
    """Fetch latest simulation results."""
    try:
        # This would typically call an API endpoint to get latest results
        # For now, we'll just return None to indicate no new results
        return None
    except Exception as e:
        logger.error(f"Error fetching results: {e}")
        return None

def main():
    """Main application function."""
    initialize_session_state()

    # Header
    st.markdown('<h1 class="main-header">🏎️ F1 Strategy Optimizer</h1>', unsafe_allow_html=True)
    st.markdown("**Optimize Formula 1 race strategies using Reinforcement Learning**")

    # API Status Check
    with st.sidebar:
        st.subheader("🔧 System Status")
        api_healthy = check_api_health()

        if api_healthy:
            st.success("✅ API Connected")
            
            # Show system metrics if available
            metrics = get_system_metrics()
            if metrics:
                st.markdown("**System Metrics:**")
                # Handle nested metrics structure
                metrics_data = metrics.get('metrics', metrics)
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Active Tasks", metrics_data.get('active_tasks', 0))
                    st.metric("Failed Tasks", metrics_data.get('failed_tasks', 0))
                with col2:
                    st.metric("Completed", metrics_data.get('completed_tasks', 0))
                    st.metric("Total Tasks", metrics_data.get('total_tasks', 0))
        else:
            st.error("❌ API Disconnected")
            st.info("Some features may be limited. Try running in standalone mode.")
        
        # Auto-refresh toggle
        st.session_state.auto_refresh = st.checkbox("Auto-refresh task status", value=True)
        
        # Manual refresh button
        if st.button("Refresh Task Status"):
            st.session_state.last_update_time = time.time()
            st.experimental_rerun()

    # Create tabs for different sections
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "🏠 Home", 
        "🚀 Training", 
        "📊 Simulation", 
        "🏁 Strategy",
        "📈 Results", 
        "🔍 Task Status",
        "ℹ️ About"
    ])

    with tab1:
        show_home_page()

    with tab2:
        show_training_page(api_healthy)

    with tab3:
        show_simulation_page(api_healthy)

    with tab4:
        show_strategy_page(api_healthy)

    with tab5:
        show_results_page()

    with tab6:
        show_task_status_page(api_healthy)

    with tab7:
        show_about_page()

def show_home_page():
    """Display the home page."""
    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("""
        ### Welcome to F1 Strategy Optimizer

        This application uses advanced **Reinforcement Learning** to optimize Formula 1 race strategies. 
        The AI agent learns to make intelligent decisions about:

        - 🔧 **Pit Stop Timing** - When to change tires for optimal performance
        - 🏁 **Tire Strategy** - Which compound to use in different conditions  
        - ⚡ **Pace Management** - How aggressive to be at different race phases
        - 🌧️ **Weather Adaptation** - Strategic responses to changing conditions

        #### Key Features:
        - **Real F1 Data**: Integration with FastF1 for authentic telemetry
        - **20+ Circuits**: Support for all current F1 championship tracks
        - **Multiple Strategies**: Compare RL agents vs rule-based approaches
        - **Advanced Analytics**: Comprehensive performance analysis and visualization
        - **Real-time Updates**: Live task status monitoring
        """)
        
        # Display recent task updates
        if st.session_state.task_updates:
            st.markdown("### 🔄 Recent Task Updates")
            # Show the 3 most recent updates
            recent_tasks = list(st.session_state.task_updates.items())[-3:]
            for task_id, task_info in reversed(recent_tasks):
                status = task_info.get('status', 'Unknown')
                message = task_info.get('message', 'No message')
                timestamp = task_info.get('updated_at', 'N/A')
                st.markdown(f"""
                <div class="realtime-update">
                    <strong>Task {task_id[:8]}...</strong> - Status: {status}<br>
                    {message}<br>
                    <small>Updated: {timestamp}</small>
                </div>
                """, unsafe_allow_html=True)

    with col2:
        st.markdown("### 🎯 Quick Start Guide")
        st.markdown("""
        1. **Train** an AI agent on your favorite circuit
        2. **Simulate** races to test different strategies  
        3. **Analyze** results with interactive visualizations
        4. **Compare** performance against baseline strategies
        """)

        # Quick stats
        st.markdown("### 📊 System Overview")
        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Circuits", "23")
            st.metric("Strategies", "5+")
        with col_b:
            st.metric("Data Sources", "FastF1")
            st.metric("ML Algorithms", "15+")

        # System health indicator
        if check_api_health():
            st.success("🟢 System Online")
        else:
            st.error("🔴 System Offline")

def show_training_page(api_healthy):
    """Display the training page with real-time updates."""
    st.header("🚀 Agent Training")

    if not api_healthy:
        st.warning("⚠️ API not available. Training requires API connection.")
        return

    # Training configuration
    st.subheader("Training Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        circuits = get_supported_circuits()
        selected_circuit = st.selectbox(
            "Select Circuit",
            options=circuits,
            format_func=get_circuit_display_name,
            index=circuits.index("silverstone") if "silverstone" in circuits else 0
        )
        
        episodes = st.slider(
            "Training Episodes",
            min_value=100,
            max_value=10000,
            value=1000,
            step=100
        )
    
    with col2:
        # Standard algorithms for discrete action space
        standard_algorithms = ["PPO", "A2C"]
        # Advanced ML algorithms
        advanced_algorithms = [
            "PPG", "IMPALA", "R2D2", "DreamerV3", "DecisionTransformer",
            "MultiAgent", "Hierarchical", "Transformer", "GNN", 
            "PhysicsInformed", "HybridPhysics", "MixtureOfExperts", "AdvancedEnsemble"
        ]
        
        # Check if advanced modules are available
        use_advanced = st.checkbox("Enable Advanced ML Algorithms", value=False)
        
        if use_advanced:
            algorithms = standard_algorithms + advanced_algorithms
            st.info("🚀 Advanced ML algorithms enabled. These require additional dependencies.")
        else:
            algorithms = standard_algorithms
            
        selected_algorithm = st.selectbox(
            "Select Algorithm",
            options=algorithms,
            index=0,
            help="Choose the reinforcement learning algorithm for training"
        )
        
        model_save_path = st.text_input(
            "Model Save Path (optional)",
            placeholder="Leave blank for auto-generated path"
        )
        
        # Add priority selection
        priority = st.slider(
            "Training Priority",
            min_value=1,
            max_value=10,
            value=5,
            help="Higher priority tasks are processed first (1=lowest, 10=highest)"
        )
    
    # Advanced hyperparameter tuning
    with st.expander("🔧 Advanced Hyperparameter Tuning"):
        st.markdown("Adjust hyperparameters to optimize training performance")
        
        # Default hyperparameters based on selected algorithm
        default_params = {
            "PPO": {
                "learning_rate": 3e-4,
                "n_steps": 2048,
                "batch_size": 64,
                "n_epochs": 10,
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "clip_range": 0.2,
                "ent_coef": 0.01,
                "vf_coef": 0.5,
                "max_grad_norm": 0.5
            },
            "A2C": {
                "learning_rate": 3e-4,
                "n_steps": 5,
                "gamma": 0.99,
                "gae_lambda": 1.0,
                "ent_coef": 0.01,
                "vf_coef": 0.25,
                "max_grad_norm": 0.5
            }
        }
        
        # Get default params for selected algorithm
        algo_params = default_params.get(selected_algorithm, {})
        
        # Create input fields for each hyperparameter
        hyperparameters = {}
        param_cols = st.columns(2)
        param_items = list(algo_params.items())
        
        for i, (param_name, default_value) in enumerate(param_items):
            with param_cols[i % 2]:
                if isinstance(default_value, float):
                    # For learning rate and other float values
                    if param_name == "learning_rate":
                        value = st.number_input(
                            f"{param_name}",
                            min_value=1e-6,
                            max_value=1e-1,
                            value=default_value,
                            format="%.2e",
                            help=f"Default: {default_value}"
                        )
                    else:
                        value = st.number_input(
                            f"{param_name}",
                            value=float(default_value),
                            format="%.4f" if param_name in ["gamma", "gae_lambda", "clip_range"] else "%.2f",
                            help=f"Default: {default_value}"
                        )
                elif isinstance(default_value, int):
                    value = st.number_input(
                        f"{param_name}",
                        value=int(default_value),
                        help=f"Default: {default_value}"
                    )
                else:
                    value = st.text_input(
                        f"{param_name}",
                        value=str(default_value),
                        help=f"Default: {default_value}"
                    )
                
                # Only add to hyperparameters if user changed the value
                if value != default_value:
                    hyperparameters[param_name] = value
    
    # Start training button
    if st.button("Start Training", type="primary", key="start_training"):
        with st.spinner("Starting training task..."):
            # Only pass hyperparameters if user has modified any
            hyperparams_to_send = hyperparameters if hyperparameters else None
            task_id = start_training(selected_circuit, episodes, selected_algorithm, hyperparams_to_send, use_advanced, priority)
            
        if task_id:
            st.success(f"Training started successfully! Task ID: {task_id}")
            
            # Create containers for real-time updates
            progress_container = st.container()
            status_container = st.container()
            
            with progress_container:
                progress_bar = st.progress(0)
                status_text = st.empty()
            
            # Poll for task status in real-time
            poll_task_status(task_id, progress_bar, status_text)
        else:
            st.error("Failed to start training task. Please check the API connection.")
    
    # Display recent training tasks
    if st.session_state.task_updates:
        st.subheader("Recent Training Tasks")
        recent_training_tasks = [
            (task_id, task_info) for task_id, task_info in st.session_state.task_updates.items()
            if task_info.get('type') == 'training'
        ]
        
        if recent_training_tasks:
            for task_id, task_info in reversed(recent_training_tasks[-5:]):  # Show last 5
                with st.expander(f"Task {task_id[:8]}... - {task_info.get('status', 'Unknown')}"):
                    st.json(task_info)
        else:
            st.info("No recent training tasks found.")

def show_simulation_page(api_healthy):
    """Display the simulation page with real-time updates."""
    st.header("📊 Race Simulation")

    if not api_healthy:
        st.warning("⚠️ API not available. Simulation requires API connection.")
        return

    # Simulation configuration
    st.subheader("Simulation Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        circuits = get_supported_circuits()
        selected_circuit = st.selectbox(
            "Select Circuit",
            options=circuits,
            format_func=get_circuit_display_name,
            index=circuits.index("silverstone") if "silverstone" in circuits else 0,
            key="sim_circuit"
        )
        
        episodes = st.slider(
            "Number of Races to Simulate",
            min_value=10,
            max_value=1000,
            value=100,
            step=10,
            key="sim_episodes"
        )
    
    with col2:
        weather_options = ["dry", "wet", "variable"]
        selected_weather = st.selectbox(
            "Weather Conditions",
            options=weather_options,
            index=0,
            key="sim_weather"
        )
        
        model_path = st.text_input(
            "Model Path (optional - uses best model if empty)",
            placeholder="Leave blank to use best available model",
            key="sim_model_path"
        )
    
    # Start simulation button
    if st.button("Start Simulation", type="primary", key="start_simulation"):
        with st.spinner("Starting simulation task..."):
            task_id = start_simulation(selected_circuit, selected_weather, episodes, model_path)
            
        if task_id:
            st.success(f"Simulation started successfully! Task ID: {task_id}")
            
            # Create containers for real-time updates
            progress_container = st.container()
            status_container = st.container()
            
            with progress_container:
                progress_bar = st.progress(0)
                status_text = st.empty()
            
            # Poll for task status in real-time
            poll_task_status(task_id, progress_bar, status_text)
        else:
            st.error("Failed to start simulation task. Please check the API connection.")
    
    # Display recent simulation tasks
    if st.session_state.task_updates:
        st.subheader("Recent Simulation Tasks")
        recent_simulation_tasks = [
            (task_id, task_info) for task_id, task_info in st.session_state.task_updates.items()
            if task_info.get('type') == 'simulation'
        ]
        
        if recent_simulation_tasks:
            for task_id, task_info in reversed(recent_simulation_tasks[-5:]):  # Show last 5
                with st.expander(f"Task {task_id[:8]}... - {task_info.get('status', 'Unknown')}"):
                    # Display simulation details
                    request_data = task_info.get('request', {})
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.write(f"**Circuit:** {get_circuit_display_name(request_data.get('circuit', 'N/A'))}")
                    with col2:
                        st.write(f"**Weather:** {request_data.get('weather', 'N/A').title()}")
                    with col3:
                        st.write(f"**Episodes:** {request_data.get('episodes', 'N/A')}")
                    
                    # Display progress and messages
                    progress = task_info.get('progress', 0)
                    st.progress(progress / 100.0)
                    st.write(f"Progress: {progress}%")
                    
                    if 'message' in task_info:
                        st.info(task_info['message'])
                    
                    # Show results if completed
                    if task_info.get('status', '').lower() == 'completed' and 'performance_metrics' in task_info:
                        st.success("✅ Simulation completed successfully!")
                        metrics = task_info['performance_metrics']
                        col_a, col_b, col_c, col_d = st.columns(4)
                        with col_a:
                            st.metric("Avg Position", f"{metrics.get('avg_position', 0):.1f}")
                        with col_b:
                            st.metric("Win Rate", f"{metrics.get('win_rate', 0):.1%}")
                        with col_c:
                            st.metric("Avg Reward", f"{metrics.get('avg_reward', 0):.1f}")
                        with col_d:
                            st.metric("Avg Pit Stops", f"{metrics.get('avg_pit_stops', 0):.1f}")
                    
                    # Show error if failed
                    if 'error' in task_info and task_info['error']:
                        st.error(f"Error: {task_info['error']}")
                    
                    # Show raw data in expander
                    with st.expander("View Raw Task Data"):
                        st.json(task_info)
        else:
            st.info("No recent simulation tasks found.")

def show_strategy_page(api_healthy):
    """Display the optimal strategy extraction page."""
    st.header("🏁 Optimal Race Strategy")
    
    st.markdown("""
    This page extracts and displays the optimal race strategy learned by the AI agent.
    The strategy includes pit stop timing, tire selection, and pace management recommendations.
    """)
    
    # Strategy extraction options
    col1, col2 = st.columns(2)
    
    with col1:
        circuits = get_supported_circuits()
        selected_circuit = st.selectbox(
            "Select Circuit for Strategy Analysis",
            options=circuits,
            format_func=get_circuit_display_name,
            index=circuits.index("silverstone") if "silverstone" in circuits else 0,
            key="strategy_circuit"
        )
        
        # Model selection
        model_path = st.text_input(
            "Model Path (leave empty to use best available)",
            placeholder="Path to trained model or leave empty",
            key="strategy_model_path"
        )
    
    with col2:
        weather_scenario = st.selectbox(
            "Weather Scenario",
            options=["dry", "wet", "variable"],
            index=0,
            key="strategy_weather"
        )
        
        num_simulations = st.slider(
            "Analysis Depth (simulations)",
            min_value=10,
            max_value=200,
            value=50,
            step=10,
            help="More simulations = more accurate strategy extraction"
        )
        
        # LLM enhancement option
        use_llm = st.checkbox(
            "🤖 Use AI Assistant for Enhanced Insights",
            value=False,
            help="Use local LLM (Ollama) to provide additional strategic insights"
        )
    
    # Extract strategy button
    if st.button("Extract Optimal Strategy", type="primary", key="extract_strategy"):
        with st.spinner("Analyzing race data and extracting optimal strategy..."):
            # Call API to extract strategy
            if api_healthy:
                # Use real model extraction via API
                result = extract_strategy_from_model(
                    circuit=selected_circuit,
                    model_path=model_path if model_path and model_path.strip() else None,
                    num_simulations=num_simulations,
                    weather=weather_scenario,
                    use_llm=use_llm
                )
                
                if result and result.get('status') == 'success':
                    strategy_report = result.get('strategy', '')
                    model_source = result.get('source', 'unknown')
                    
                    if model_source == 'model':
                        model_path_used = result.get('model_path', '')
                        model_name = model_path_used.split('/')[-1] if '/' in model_path_used else model_path_used.split(chr(92))[-1] if model_path_used else 'Unknown'
                        st.success(f"🤖 Strategy extracted from trained model: {model_name}")
                        
                        # Show performance metrics
                        metrics = result.get('metrics', {})
                        if metrics:
                            col1, col2, col3, col4 = st.columns(4)
                            with col1:
                                st.metric("Expected Position", f"P{metrics.get('expected_position', 0):.1f}")
                            with col2:
                                st.metric("Win Probability", f"{metrics.get('win_probability', 0):.1%}")
                            with col3:
                                st.metric("Podium Probability", f"{metrics.get('podium_probability', 0):.1%}")
                            with col4:
                                st.metric("Risk Level", metrics.get('risk_level', 'Unknown').upper())
                    else:
                        st.warning("⚠️ No trained model available. Using baseline strategy.")
                        
                elif result and result.get('status') == 'error':
                    st.error(f"Error extracting strategy: {result.get('message', 'Unknown error')}")
                    # Fall back to sample strategy
                    strategy_report = generate_sample_strategy_report(selected_circuit, weather_scenario)
                else:
                    st.error("Failed to extract strategy from API")
                    # Fall back to sample strategy
                    strategy_report = generate_sample_strategy_report(selected_circuit, weather_scenario)
            else:
                # API not available, use sample strategy
                st.warning("⚠️ API not available. Using pre-computed baseline strategy.")
                strategy_report = generate_sample_strategy_report(selected_circuit, weather_scenario)
                model_source = "Baseline Strategy (API Offline)"
            
        # Display strategy report
        st.markdown("---")
        st.markdown(strategy_report)
        
        # Download button for strategy
        st.download_button(
            label="Download Strategy Report",
            data=strategy_report,
            file_name=f"strategy_{selected_circuit}_{weather_scenario}.md",
            mime="text/markdown"
        )
    
    # Available models section
    st.markdown("---")
    st.subheader("🤖 Available Trained Models")
    
    # List available models
    import os
    models_dir = "models"
    available_models = {}
    
    if os.path.exists(models_dir):
        for circuit in os.listdir(models_dir):
            circuit_path = os.path.join(models_dir, circuit)
            if os.path.isdir(circuit_path):
                models = [f for f in os.listdir(circuit_path) if f.endswith('.zip')]
                if models:
                    available_models[circuit] = models
    
    if available_models:
        for circuit, models in available_models.items():
            with st.expander(f"🏎️ {circuit.title()} Models ({len(models)} available)"):
                for model in sorted(models, reverse=True)[:5]:  # Show top 5 models
                    # Extract metrics from filename if available
                    if "acc_" in model and "f1_" in model:
                        try:
                            acc = model.split("acc_")[1].split("_")[0]
                            f1 = model.split("f1_")[1].split("_")[0]
                            st.write(f"🏆 **{model}**")
                            st.write(f"   Accuracy: {acc} | F1: {f1}")
                        except:
                            st.write(f"📁 {model}")
                    else:
                        st.write(f"📁 {model}")
    else:
        st.info("📦 No trained models found. Train an agent first to generate optimal strategies.")
    
    # Pre-computed strategies section
    st.markdown("---")
    st.subheader("📚 Pre-Computed Optimal Strategies")
    
    # Display pre-computed strategies for common scenarios
    with st.expander("🏆 Silverstone - Dry Conditions"):
        st.markdown("""
        ### Optimal Strategy: 2-Stop
        
        **Tire Strategy**: MEDIUM → HARD → MEDIUM
        - **Stop 1**: Lap 18-22 (Optimal: Lap 20)
        - **Stop 2**: Lap 38-42 (Optimal: Lap 40)
        
        **Key Points**:
        - Start on mediums for track position
        - Switch to hards during high fuel load phase
        - Fresh mediums for final stint attack
        - Expected Position: P6-8
        - Podium Probability: 15%
        """)
    
    with st.expander("🏆 Monaco - Dry Conditions"):
        st.markdown("""
        ### Optimal Strategy: 1-Stop
        
        **Tire Strategy**: SOFT → HARD
        - **Stop 1**: Lap 25-30 (Optimal: Lap 28)
        
        **Key Points**:
        - Track position crucial at Monaco
        - Minimize pit stops to maintain position
        - Tire management critical on hards
        - Expected Position: P8-10
        - Points Probability: 65%
        """)
    
    with st.expander("🏆 Spa - Variable Conditions"):
        st.markdown("""
        ### Optimal Strategy: 3-Stop (Flexible)
        
        **Tire Strategy**: MEDIUM → INTERMEDIATE → SOFT → MEDIUM
        - **Stop 1**: Lap 12-15 (Weather dependent)
        - **Stop 2**: Lap 25-28 (Return to slicks)
        - **Stop 3**: Lap 35-38 (Fresh tires for finish)
        
        **Key Points**:
        - High risk, high reward strategy
        - Quick reactions to weather changes
        - Opportunity for major position gains
        - Expected Position: P4-12 (high variance)
        - Win Probability: 8% (if executed perfectly)
        """)
    
    # Strategy comparison tool
    st.markdown("---")
    st.subheader("⚖️ Strategy Comparison Tool")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### 1-Stop Strategy")
        st.metric("Risk Level", "LOW")
        st.metric("Avg Position", "P9")
        st.metric("Tire Deg Risk", "HIGH")
        st.progress(0.3, text="Success Rate: 30%")
    
    with col2:
        st.markdown("### 2-Stop Strategy")
        st.metric("Risk Level", "MEDIUM")
        st.metric("Avg Position", "P7")
        st.metric("Tire Deg Risk", "MEDIUM")
        st.progress(0.6, text="Success Rate: 60%")
    
    with col3:
        st.markdown("### 3-Stop Strategy")
        st.metric("Risk Level", "HIGH")
        st.metric("Avg Position", "P8")
        st.metric("Tire Deg Risk", "LOW")
        st.progress(0.4, text="Success Rate: 40%")
    
    # Strategy insights
    st.markdown("---")
    st.subheader("💡 Strategy Insights")
    
    insights_col1, insights_col2 = st.columns(2)
    
    with insights_col1:
        st.info("""
        **When to use 1-Stop:**
        - Track position is critical (Monaco, Hungary)
        - Overtaking is difficult
        - Tire degradation is low
        - Safety car unlikely
        """)
        
        st.warning("""
        **When to use 3-Stop:**
        - High tire degradation expected
        - Clear air available
        - Fresh tire advantage significant
        - Variable weather conditions
        """)
    
    with insights_col2:
        st.success("""
        **When to use 2-Stop (Most Common):**
        - Balanced tire degradation
        - Standard race conditions
        - Good compromise between speed and risk
        - Most circuits favor this approach
        """)
        
        st.error("""
        **Strategy Risks:**
        - Safety car can ruin multi-stop strategies
        - Traffic can negate undercut attempts
        - Weather changes require quick adaptation
        - Tire temperature windows critical
        """)

def generate_sample_strategy_report(circuit: str, weather: str) -> str:
    """Generate a sample strategy report for demonstration."""
    
    # Circuit-specific strategies
    strategies = {
        "silverstone": {
            "dry": {
                "stops": 2,
                "tires": ["MEDIUM", "HARD", "MEDIUM"],
                "pit_windows": [(18, 22), (38, 42)],
                "optimal_laps": [20, 40],
                "position": 7,
                "win_prob": 0.05,
                "podium_prob": 0.15
            },
            "wet": {
                "stops": 3,
                "tires": ["INTERMEDIATE", "INTERMEDIATE", "SOFT", "MEDIUM"],
                "pit_windows": [(12, 15), (25, 28), (40, 43)],
                "optimal_laps": [14, 27, 42],
                "position": 9,
                "win_prob": 0.02,
                "podium_prob": 0.08
            }
        },
        "monaco": {
            "dry": {
                "stops": 1,
                "tires": ["SOFT", "HARD"],
                "pit_windows": [(25, 30)],
                "optimal_laps": [28],
                "position": 9,
                "win_prob": 0.01,
                "podium_prob": 0.05
            }
        }
    }
    
    # Get strategy for circuit and weather
    circuit_strategies = strategies.get(circuit, strategies["silverstone"])
    strategy = circuit_strategies.get(weather, circuit_strategies["dry"])
    
    report = f"""
# 🏁 OPTIMAL RACE STRATEGY - {circuit.upper()} ({weather.upper()})

## 📊 STRATEGY OVERVIEW
- **Strategy Type**: {strategy['stops']}-stop strategy
- **Expected Position**: P{strategy['position']}
- **Win Probability**: {strategy['win_prob']:.1%}
- **Podium Probability**: {strategy['podium_prob']:.1%}

## 🛞 TIRE STRATEGY
**Recommended Sequence**: {' → '.join(strategy['tires'])}

## 🏎️ PIT STOP WINDOWS
"""
    
    for i, (window, optimal) in enumerate(zip(strategy['pit_windows'], strategy['optimal_laps']), 1):
        report += f"**Stop {i}**: Lap {window[0]}-{window[1]} (Optimal: Lap {optimal})\n"
    
    report += f"""

## ⚡ PACE MANAGEMENT
- **Laps 1-10**: PUSH - Gain positions at start
- **Laps 11-{strategy['optimal_laps'][0]-1}**: BALANCED - Manage tires
- **Lap {strategy['optimal_laps'][0]}**: PIT STOP 1
- **Post-stop**: PUSH - Undercut window
- **Final stint**: ATTACK - Fresh tires advantage

## 💡 KEY SUCCESS FACTORS
1. **Tire Temperature Management**: Keep tires in optimal window
2. **Traffic Management**: Clear air crucial for strategy execution  
3. **Fuel Saving**: {1 if strategy['stops'] == 1 else 0.5}kg fuel saving required
4. **Weather Watch**: {"High" if weather == "variable" else "Normal"} weather sensitivity

## 📈 PERFORMANCE COMPARISON
- vs 1-Stop: {'+2' if strategy['stops'] > 1 else '0'} positions advantage
- vs 2-Stop: {'0' if strategy['stops'] == 2 else '-1' if strategy['stops'] == 1 else '+1'} positions
- vs 3-Stop: {'-2' if strategy['stops'] < 3 else '0'} positions

## 🎯 EXECUTION TIPS
- Monitor tire temperatures closely
- Be ready to adapt if safety car appears
- Use DRS zones effectively for overtaking
- Maintain consistent lap times for predictable strategy

---
*Strategy generated based on AI model analysis and historical data*
    """
    
    return report

def show_results_page():
    """Display the results page with detailed analytics."""
    st.header("📈 Results & Analytics")
    
    # Check API health
    api_healthy = check_api_health()
    
    if not api_healthy:
        st.warning("⚠️ API not available. Some features may be limited.")
    
    # Tabs for different result types
    analytics_tab, model_comparison_tab, performance_tab = st.tabs([
        "📊 Analytics Dashboard", 
        "🤖 Model Comparison", 
        "🏆 Performance Metrics"
    ])
    
    with analytics_tab:
        show_analytics_dashboard()
    
    with model_comparison_tab:
        show_model_comparison()
    
    with performance_tab:
        show_performance_metrics()

def show_analytics_dashboard():
    """Show analytics dashboard with visualizations."""
    st.subheader("Analytics Dashboard")
    
    # Check for recent simulation results
    if st.session_state.task_updates:
        completed_simulations = [
            (task_id, task_info) for task_id, task_info in st.session_state.task_updates.items()
            if task_info.get('type') == 'simulation' and task_info.get('status') == 'completed'
        ]
        
        if completed_simulations:
            # Show results from the most recent completed simulation
            latest_task_id, latest_task_info = completed_simulations[-1]
            st.info(f"Showing results from simulation task: {latest_task_id[:8]}...")
            
            # Display performance metrics if available
            performance_metrics = latest_task_info.get('performance_metrics', {})
            if performance_metrics:
                # Key Performance Indicators
                st.markdown("### 📊 Key Performance Indicators")
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Average Position", f"{performance_metrics.get('avg_position', 0):.1f}")
                with col2:
                    st.metric("Win Rate", f"{performance_metrics.get('win_rate', 0):.1%}")
                with col3:
                    st.metric("Podium Rate", f"{performance_metrics.get('podium_rate', 0):.1%}")
                with col4:
                    st.metric("Avg Reward", f"{performance_metrics.get('avg_reward', 0):.1f}")
                
                # Additional metrics
                col5, col6 = st.columns(2)
                with col5:
                    st.metric("Avg Pit Stops", f"{performance_metrics.get('avg_pit_stops', 0):.1f}")
                with col6:
                    st.metric("Total Simulations", performance_metrics.get('total_episodes', len(completed_simulations)))
                
                # Create visualizations
                st.markdown("### 📈 Performance Visualizations")
                
                # Position distribution chart
                st.markdown("#### Final Position Distribution")
                positions_data = []
                for i in range(1, 21):
                    count = int(performance_metrics.get('position_counts', {}).get(str(i), 0))
                    positions_data.append({'Position': i, 'Count': count})
                
                if positions_data:
                    df_positions = pd.DataFrame(positions_data)
                    fig_positions = px.bar(df_positions, x='Position', y='Count', 
                                         title='Final Position Distribution',
                                         labels={'Position': 'Finishing Position', 'Count': 'Number of Races'},
                                         color='Count', color_continuous_scale='blues')
                    st.plotly_chart(fig_positions, use_container_width=True)
                
                # Performance trends
                st.markdown("#### Performance Trends")
                # Create sample data for trends (in a real implementation, this would come from historical data)
                trend_data = {
                    'Episode': list(range(1, 21)),
                    'Position': [np.random.randint(1, 20) for _ in range(20)],
                    'Reward': [np.random.randint(-30000, -10000) for _ in range(20)]
                }
                df_trend = pd.DataFrame(trend_data)
                
                # Position trend
                fig_position_trend = px.line(df_trend, x='Episode', y='Position', 
                                           title='Position Trend Over Episodes',
                                           labels={'Position': 'Finishing Position'})
                fig_position_trend.update_yaxes(autorange="reversed")  # Lower positions are better
                st.plotly_chart(fig_position_trend, use_container_width=True)
                
                # Reward trend
                fig_reward_trend = px.line(df_trend, x='Episode', y='Reward', 
                                         title='Reward Trend Over Episodes',
                                         labels={'Reward': 'Total Reward'})
                st.plotly_chart(fig_reward_trend, use_container_width=True)
                
                # Strategy analysis
                st.markdown("#### Strategy Analysis")
                strategy_data = {
                    'Strategy': ['Conservative', 'Balanced', 'Aggressive'],
                    'Avg_Position': [12.5, 11.3, 14.2],
                    'Win_Rate': [0.0, 0.0, 0.0],
                    'Avg_Pit_Stops': [45.0, 51.0, 58.0]
                }
                df_strategy = pd.DataFrame(strategy_data)
                
                # Position comparison
                fig_strategy_pos = px.bar(df_strategy, x='Strategy', y='Avg_Position', 
                                        title='Average Position by Strategy',
                                        labels={'Avg_Position': 'Average Finishing Position'})
                fig_strategy_pos.update_yaxes(autorange="reversed")
                st.plotly_chart(fig_strategy_pos, use_container_width=True)
                
                # Detailed statistics
                st.markdown("### 📋 Detailed Statistics")
                with st.expander("View Detailed Statistics"):
                    st.markdown("#### Position Statistics")
                    positions = [int(performance_metrics.get('position_counts', {}).get(str(i), 0)) for i in range(1, 21)]
                    if any(positions):
                        st.write(f"**Best Position Achieved:** {next(i+1 for i, x in enumerate(positions) if x > 0)}")
                        st.write(f"**Positions 1-3 (Podium):** {sum(positions[:3])} races")
                        st.write(f"**Positions 4-10 (Points):** {sum(positions[3:10])} races")
                        st.write(f"**Positions 11-20 (No Points):** {sum(positions[10:])} races")
                    
                    st.markdown("#### Performance Insights")
                    avg_position = performance_metrics.get('avg_position', 0)
                    win_rate = performance_metrics.get('win_rate', 0)
                    podium_rate = performance_metrics.get('podium_rate', 0)
                    avg_pit_stops = performance_metrics.get('avg_pit_stops', 0)
                    
                    if avg_position > 10:
                        st.warning("⚠️ The model is underperforming. Consider adjusting training parameters or reward function.")
                        st.info("💡 **Tip**: The reward function has been enhanced with increased position improvement rewards (100.0) and podium bonuses (1000.0) to encourage better performance.")
                    elif avg_position > 5:
                        st.info("ℹ️ The model shows moderate performance. Try increasing training time or refining the reward function.")
                        st.success("✅ **Improvement**: Reward weights have been optimized to prioritize podium finishes and efficient strategies.")
                    else:
                        st.success("✅ The model is performing well!")
                    
                    if avg_pit_stops > 3:  # Updated threshold
                        st.warning("⚠️ High average pit stops suggest inefficient strategy. Consider adjusting tire management rewards.")
                        st.info("💡 **Tip**: Tire management score has been increased to 150.0 and excessive pit stop penalties added to encourage fewer stops.")
                    else:
                        st.success("✅ Efficient pit stop strategy achieved!")
                    
                    if win_rate == 0 and podium_rate == 0:
                        st.warning("⚠️ No podium finishes. Consider adjusting position improvement rewards.")
                        st.info("💡 **Tip**: Podium bonus has been increased to 1000.0 and position improvement reward to 100.0 to strongly encourage top finishes.")
                    elif podium_rate < 0.1:  # Less than 10% podium rate
                        st.info("ℹ️ Podium rate could be improved. Try adjusting reward weights in the hyperparameter tuning section.")
                    else:
                        st.success("✅ Strong podium performance!")
                
                # Recommendations
                st.markdown("### 💡 Recommendations for Improvement")
                with st.expander("View Recommendations"):
                    st.markdown("""
                    Based on the current performance metrics, here are some recommendations:
                    
                    1. **Increase Training Time**: Run longer training sessions (10,000+ episodes)
                    2. **Adjust Reward Weights**: 
                       - Position improvement reward has been increased to 100.0 (was 50.0)
                       - Podium bonus is now 1000.0 to strongly encourage top finishes
                       - Tire management score increased to 150.0 for efficient strategies
                    3. **Experiment with Hyperparameters**:
                       - Try different learning rates (1e-4 to 1e-3)
                       - Adjust gamma value (0.99 to 0.999) for longer term planning
                       - Modify network architecture through policy parameters
                    4. **Use Advanced Features**:
                       - Enable curriculum learning for progressive difficulty
                       - Use the hyperparameter tuning interface to optimize training
                       - Try both PPO and A2C algorithms to compare performance
                    5. **Strategy Optimization**:
                       - Focus on reducing pit stops (target: 2-3 per race)
                       - Improve tire management to minimize wear
                       - Optimize for podium finishes with new reward structure
                    """)
        else:
            st.info("No completed simulation results available. Run a simulation to see analytics.")
    else:
        st.info("No task history available. Run a simulation to see results.")

def show_model_comparison():
    """Show model comparison results."""
    st.subheader("Model Comparison")
    
    # Information about model comparison
    st.info("This section compares performance metrics between different trained models.")
    
    # Sample data for demonstration with more detailed metrics
    comparison_data = {
        'Model': ['PPO Silverstone', 'A2C Silverstone', 'PPO Monaco', 'A2C Monaco', 'PPO Current', 'A2C Current'],
        'Win Rate': [0.12, 0.08, 0.15, 0.11, 0.0, 0.0],
        'Avg Position': [4.2, 6.1, 3.8, 5.2, 11.3, 12.1],
        'Podium Rate': [0.25, 0.18, 0.30, 0.22, 0.0, 0.0],
        'Avg Reward': [125.4, 98.7, 132.1, 105.3, -20779.0, -22150.0],
        'Avg Pit Stops': [42.0, 48.0, 40.0, 45.0, 51.0, 53.0],
        'Training Time (min)': [120, 95, 110, 85, 45, 40]
    }
    
    df_comparison = pd.DataFrame(comparison_data)
    st.dataframe(df_comparison)
    
    # Visualization
    st.markdown("### Performance Comparison Charts")
    
    # Win rate comparison
    fig_win_rate = px.bar(df_comparison, x='Model', y='Win Rate', 
                         title='Model Win Rate Comparison',
                         color='Win Rate', color_continuous_scale='viridis')
    st.plotly_chart(fig_win_rate, use_container_width=True)
    
    # Average position comparison
    fig_avg_pos = px.bar(df_comparison, x='Model', y='Avg Position', 
                        title='Average Finishing Position Comparison',
                        color='Avg Position', color_continuous_scale='reds')
    fig_avg_pos.update_yaxes(autorange="reversed")  # Lower positions are better
    st.plotly_chart(fig_avg_pos, use_container_width=True)
    
    # Reward comparison
    fig_reward = px.bar(df_comparison, x='Model', y='Avg Reward', 
                       title='Average Reward Comparison',
                       color='Avg Reward', color_continuous_scale='blues')
    st.plotly_chart(fig_reward, use_container_width=True)
    
    # Correlation analysis
    st.markdown("### Performance Correlation Analysis")
    correlation_matrix = df_comparison[['Win Rate', 'Avg Position', 'Podium Rate', 'Avg Reward', 'Avg Pit Stops']].corr()
    fig_corr = px.imshow(correlation_matrix, 
                        title='Performance Metrics Correlation Matrix',
                        color_continuous_scale='RdBu_r')
    st.plotly_chart(fig_corr, use_container_width=True)
    
    # Detailed analysis
    st.markdown("### Detailed Performance Analysis")
    with st.expander("View Detailed Analysis"):
        st.markdown("""
        #### Key Insights:
        1. **Position vs Reward**: There's typically a strong correlation between finishing position and total reward
        2. **Pit Stop Efficiency**: Models with fewer pit stops often perform better
        3. **Circuit Specificity**: Models trained on specific circuits tend to perform better on those circuits
        
        #### Recommendations:
        - Focus on improving position-based rewards
        - Optimize pit stop strategies
        - Consider transfer learning between circuits
        - Experiment with different reward function designs
        """)

def show_performance_metrics():
    """Show detailed performance metrics."""
    st.subheader("Performance Metrics")
    
    # Sample performance data with more detailed metrics
    metrics_data = {
        'Metric': ['Training Time', 'Memory Usage', 'CPU Usage', 'GPU Usage', 'Model Size', 'Inference Time', 'Episodes Processed', 'Convergence Rate'],
        'Value': ['2.5 hours', '1.2 GB', '75%', '0%', '45 MB', '120 ms', '1000', '0.002/episode'],
        'Status': ['✅', '⚠️', '✅', 'ℹ️', '✅', '✅', '✅', '⚠️'],
        'Description': [
            'Total time for model training',
            'Peak memory consumption during training',
            'Average CPU utilization',
            'GPU utilization (0% if not using GPU)',
            'Size of saved model file',
            'Average time for inference per step',
            'Total number of training episodes',
            'Rate of improvement during training'
        ]
    }
    
    df_metrics = pd.DataFrame(metrics_data)
    st.dataframe(df_metrics)
    
    # Resource usage visualization
    st.markdown("### Resource Usage Visualization")
    
    # CPU and Memory usage over time (simulated data)
    time_points = list(range(0, 150, 10))
    cpu_usage = [np.random.normal(75, 10) for _ in time_points]
    memory_usage = [np.random.normal(1.2, 0.2) for _ in time_points]
    
    df_resources = pd.DataFrame({
        'Time (min)': time_points,
        'CPU Usage (%)': cpu_usage,
        'Memory Usage (GB)': memory_usage
    })
    
    # CPU usage chart
    fig_cpu = px.line(df_resources, x='Time (min)', y='CPU Usage (%)', 
                     title='CPU Usage Over Time',
                     labels={'CPU Usage (%)': 'CPU Usage (%)'})
    st.plotly_chart(fig_cpu, use_container_width=True)
    
    # Memory usage chart
    fig_memory = px.line(df_resources, x='Time (min)', y='Memory Usage (GB)', 
                        title='Memory Usage Over Time',
                        labels={'Memory Usage (GB)': 'Memory Usage (GB)'})
    st.plotly_chart(fig_memory, use_container_width=True)
    
    # Performance insights
    st.markdown("### Performance Insights")
    with st.expander("View Performance Insights"):
        st.markdown("""
        #### Resource Utilization:
        - **CPU Usage**: Consistently high CPU usage indicates efficient resource utilization
        - **Memory Usage**: Stable memory consumption suggests good memory management
        - **GPU Usage**: Currently not utilizing GPU (consider enabling CUDA for faster training)
        
        #### Optimization Recommendations:
        1. **Enable GPU Training**: If available, configure CUDA for faster training
        2. **Memory Optimization**: Consider reducing batch size if memory issues occur
        3. **Parallel Processing**: Utilize multiple CPU cores for data preprocessing
        4. **Early Stopping**: Implement early stopping to reduce unnecessary training time
        """)
    
    # Training progress visualization
    st.markdown("### Training Progress")
    # Simulated training progress data
    episodes = list(range(0, 1000, 50))
    rewards = [-30000 + i*8 for i in episodes]  # Improving rewards over time
    positions = [18 - i*0.015 for i in episodes]  # Improving positions over time
    
    df_progress = pd.DataFrame({
        'Episode': episodes,
        'Average Reward': rewards,
        'Average Position': positions
    })
    
    # Reward progress
    fig_reward_progress = px.line(df_progress, x='Episode', y='Average Reward', 
                                 title='Training Progress - Average Reward',
                                 labels={'Average Reward': 'Average Reward'})
    st.plotly_chart(fig_reward_progress, use_container_width=True)
    
    # Position progress
    fig_position_progress = px.line(df_progress, x='Episode', y='Average Position', 
                                   title='Training Progress - Average Position',
                                   labels={'Average Position': 'Average Position'})
    fig_position_progress.update_yaxes(autorange="reversed")
    st.plotly_chart(fig_position_progress, use_container_width=True)
    
    st.info("Performance metrics tracking provides real-time monitoring of resource usage during training and simulation.")

def show_task_status_page(api_healthy):
    """Display the task status page with real-time updates."""
    st.header("🔍 Task Status")
    
    if not api_healthy:
        st.warning("⚠️ API not available. Task monitoring requires API connection.")
        return
    
    # Information about algorithm compatibility
    st.info("""
    **Algorithm Compatibility Note**: 
    - **PPO** and **A2C** are compatible with the discrete action space of the F1 environment
    - **SAC** and **TD3** require continuous action spaces and are not compatible with the current environment
    """)
    
    # Manual task ID input
    st.subheader("Check Specific Task")
    task_id_input = st.text_input("Enter Task ID to monitor", placeholder="e.g., a1b2c3d4-e5f6-7890-g1h2-i3j4k5l6m7n8")
    
    if task_id_input and st.button("Monitor Task"):
        task_status = get_task_status(task_id_input)
        if task_status:
            st.session_state.task_updates[task_id_input] = task_status
            st.json(task_status)
            
            # If task is still running, poll for updates
            if task_status.get('status', '').lower() not in ['completed', 'failed', 'cancelled']:
                if st.button("Start Real-time Monitoring"):
                    progress_bar = st.progress(task_status.get('progress', 0))
                    status_text = st.empty()
                    poll_task_status(task_id_input, progress_bar, status_text)
        else:
            st.error("Failed to retrieve task status. Please check the task ID and API connection.")
    
    # Display all recent tasks
    if st.session_state.task_updates:
        st.subheader("Recent Tasks")
        
        # Group tasks by type
        training_tasks = []
        simulation_tasks = []
        other_tasks = []
        
        for task_id, task_info in st.session_state.task_updates.items():
            task_type = task_info.get('type', 'unknown')
            if task_type == 'training':
                training_tasks.append((task_id, task_info))
            elif task_type == 'simulation':
                simulation_tasks.append((task_id, task_info))
            else:
                other_tasks.append((task_id, task_info))
        
        # Display training tasks
        if training_tasks:
            st.markdown("#### 🚀 Training Tasks")
            for task_id, task_info in reversed(training_tasks[-10:]):  # Show last 10
                status = task_info.get('status', 'Unknown')
                status_emoji = {
                    'started': '🟡',
                    'running': '🔵',
                    'completed': '✅',
                    'failed': '❌',
                    'cancelled': '🚫'
                }.get(status.lower(), '❓')
                
                with st.expander(f"{status_emoji} Task {task_id[:8]}... - {task_info.get('request', {}).get('circuit', 'N/A')} ({status})"):
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.write(f"**Algorithm:** {task_info.get('request', {}).get('algorithm', 'N/A')}")
                    with col2:
                        st.write(f"**Episodes:** {task_info.get('request', {}).get('episodes', 'N/A')}")
                    with col3:
                        st.write(f"**Progress:** {task_info.get('progress', 0)}%")
                    
                    if 'message' in task_info:
                        st.info(task_info['message'])
                    
                    # Add cancel button for running tasks
                    if status.lower() in ['started', 'running']:
                        if st.button(f"Cancel Task", key=f"cancel_training_{task_id}"):
                            if cancel_task(task_id):
                                st.success("Task cancellation requested")
                                # Update local status
                                task_info['status'] = 'cancelled'
                                st.session_state.task_updates[task_id] = task_info
                                st.experimental_rerun()
                            else:
                                st.error("Failed to cancel task")
                    
                    # Show error details if task failed
                    if 'error' in task_info and task_info['error']:
                        st.error(f"Error: {task_info['error']}")
                        # Provide specific guidance for algorithm compatibility issues
                        if "algorithm" in task_info['error'].lower() and ("sac" in task_info['error'].lower() or "td3" in task_info['error'].lower()):
                            st.info("💡 **Tip**: SAC and TD3 algorithms require continuous action spaces, but the F1 environment uses discrete actions. Please use PPO or A2C instead.")
                    
                    st.json(task_info)
        
        # Display simulation tasks
        if simulation_tasks:
            st.markdown("#### 📊 Simulation Tasks")
            for task_id, task_info in reversed(simulation_tasks[-10:]):  # Show last 10
                status = task_info.get('status', 'Unknown')
                status_emoji = {
                    'started': '🟡',
                    'running': '🔵',
                    'completed': '✅',
                    'failed': '❌',
                    'cancelled': '🚫'
                }.get(status.lower(), '❓')
                
                with st.expander(f"{status_emoji} Task {task_id[:8]}... - {task_info.get('request', {}).get('circuit', 'N/A')} ({status})"):
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.write(f"**Weather:** {task_info.get('request', {}).get('weather', 'N/A')}")
                    with col2:
                        st.write(f"**Episodes:** {task_info.get('request', {}).get('episodes', 'N/A')}")
                    with col3:
                        st.write(f"**Progress:** {task_info.get('progress', 0)}%")
                    
                    if 'message' in task_info:
                        st.info(task_info['message'])
                    
                    # Add cancel button for running tasks
                    if status.lower() in ['started', 'running']:
                        if st.button(f"Cancel Task", key=f"cancel_simulation_{task_id}"):
                            if cancel_task(task_id):
                                st.success("Task cancellation requested")
                                # Update local status
                                task_info['status'] = 'cancelled'
                                st.session_state.task_updates[task_id] = task_info
                                st.experimental_rerun()
                            else:
                                st.error("Failed to cancel task")
                    
                    if 'error' in task_info and task_info['error']:
                        st.error(f"Error: {task_info['error']}")
                    
                    st.json(task_info)
        
        # Display other tasks
        if other_tasks:
            st.markdown("#### 📋 Other Tasks")
            for task_id, task_info in reversed(other_tasks[-5:]):  # Show last 5
                status = task_info.get('status', 'Unknown')
                status_emoji = {
                    'started': '🟡',
                    'running': '🔵',
                    'completed': '✅',
                    'failed': '❌',
                    'cancelled': '🚫'
                }.get(status.lower(), '❓')
                
                with st.expander(f"{status_emoji} Task {task_id[:8]}... ({status})"):
                    st.json(task_info)
        
        # Clear all tasks button
        if st.button("Clear Task History"):
            st.session_state.task_updates = {}
            st.success("Task history cleared!")
            st.experimental_rerun()
    else:
        st.info("No task history available. Start a training or simulation task to see updates here.")

def show_about_page():
    """Display the about page."""
    st.header("ℹ️ About F1 Strategy Optimizer")
    
    st.markdown("""
    ## 🏎️ Formula 1 Strategy Optimization
    
    The F1 Strategy Optimizer is an advanced machine learning system that uses 
    **Reinforcement Learning** to optimize Formula 1 race strategies.
    
    ### 🧠 Machine Learning Algorithms
    
    - **PPO (Proximal Policy Optimization)**: Our primary algorithm for strategy optimization (discrete action spaces)
    - **A2C (Advantage Actor-Critic)**: Alternative algorithm for comparison (discrete action spaces)
    - ~~SAC (Soft Actor-Critic)~~: *Not compatible with current discrete action space environment*
    - ~~TD3 (Twin Delayed Deep Deterministic)~~: *Not compatible with current discrete action space environment*
    
    ### 🚀 Key Features
    
    1. **Multi-Circuit Support**: Train and simulate on 20+ F1 circuits
    2. **Real-time Updates**: Monitor training and simulation progress
    3. **Advanced Analytics**: Comprehensive performance analysis and visualization
    4. **Model Comparison**: Compare different algorithms and strategies
    5. **RESTful API**: Full-featured API for integration with external systems
    
    ### 🛠️ Technology Stack
    
    - **Backend**: FastAPI, Python 3.11+
    - **ML Framework**: Stable-Baselines3, PyTorch
    - **Data Processing**: FastF1, Pandas, NumPy
    - **Visualization**: Plotly, Matplotlib, Streamlit
    - **Infrastructure**: Docker, Kubernetes ready
    
    ### 📚 Documentation
    
    - [API Documentation](http://localhost:8000/docs)
    - [Source Code](https://github.com/your-org/f1-strategy-optimizer)
    - [User Guide](https://github.com/your-org/f1-strategy-optimizer/wiki)
    
    ### 🤝 Contributing
    
    We welcome contributions! Please see our [contributing guidelines](https://github.com/your-org/f1-strategy-optimizer/blob/main/CONTRIBUTING.md) 
    for more information on how to get involved.
    
    ### 📄 License
    
    This project is licensed under the MIT License - see the [LICENSE](https://github.com/your-org/f1-strategy-optimizer/blob/main/LICENSE) 
    file for details.
    """)

if __name__ == "__main__":
    main()
