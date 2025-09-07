"""
Advanced Monitoring and Observability Module.

This module provides comprehensive monitoring, real-time visualization,
A/B testing framework, and performance tracking for the F1 Strategy Optimizer.
"""

import logging
from typing import Dict, List, Any, Optional, Tuple, Callable
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import json
from pathlib import Path
import threading
import queue
import time
from dataclasses import dataclass, asdict
from collections import deque
import asyncio
import websockets

from prometheus_client import Counter, Histogram, Gauge, Summary, start_http_server
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc

from .config import config
from .utils.logger import setup_logger

logger = setup_logger(__name__)


# Prometheus metrics
training_episodes = Counter('f1_training_episodes_total', 'Total training episodes', ['circuit', 'algorithm'])
training_rewards = Histogram('f1_training_rewards', 'Training rewards distribution', ['circuit', 'algorithm'])
model_performance = Gauge('f1_model_performance', 'Model performance metrics', ['metric', 'circuit'])
api_requests = Counter('f1_api_requests_total', 'Total API requests', ['endpoint', 'method', 'status'])
api_latency = Histogram('f1_api_latency_seconds', 'API request latency', ['endpoint', 'method'])
active_training_jobs = Gauge('f1_active_training_jobs', 'Number of active training jobs')
simulation_time = Summary('f1_simulation_time_seconds', 'Time spent in simulations', ['circuit'])


@dataclass
class MetricSnapshot:
    """Snapshot of metrics at a point in time."""
    timestamp: datetime
    metric_name: str
    value: float
    tags: Dict[str, str]
    
    def to_dict(self):
        """Convert to dictionary."""
        return {
            'timestamp': self.timestamp.isoformat(),
            'metric_name': self.metric_name,
            'value': self.value,
            'tags': self.tags
        }


class RealtimeMonitor:
    """Real-time monitoring and visualization system."""
    
    def __init__(self, buffer_size: int = 1000):
        """
        Initialize real-time monitor.
        
        Args:
            buffer_size: Size of metric buffer
        """
        self.buffer_size = buffer_size
        self.metrics_buffer = deque(maxlen=buffer_size)
        self.websocket_clients = set()
        self.monitoring_thread = None
        self.stop_monitoring = threading.Event()
        
    def start_monitoring(self, port: int = 8765):
        """
        Start monitoring server.
        
        Args:
            port: WebSocket server port
        """
        # Start Prometheus metrics server
        start_http_server(9090)
        logger.info("Started Prometheus metrics server on port 9090")
        
        # Start WebSocket server for real-time updates
        self.monitoring_thread = threading.Thread(
            target=self._run_websocket_server,
            args=(port,)
        )
        self.monitoring_thread.start()
        logger.info(f"Started WebSocket server on port {port}")
    
    def _run_websocket_server(self, port: int):
        """Run WebSocket server for real-time updates."""
        async def handler(websocket, path):
            """Handle WebSocket connections."""
            self.websocket_clients.add(websocket)
            try:
                await websocket.wait_closed()
            finally:
                self.websocket_clients.remove(websocket)
        
        async def broadcast_metrics():
            """Broadcast metrics to all connected clients."""
            while not self.stop_monitoring.is_set():
                if self.metrics_buffer and self.websocket_clients:
                    # Get latest metrics
                    latest_metrics = list(self.metrics_buffer)[-10:]
                    data = json.dumps([m.to_dict() for m in latest_metrics])
                    
                    # Broadcast to all clients
                    disconnected = set()
                    for client in self.websocket_clients:
                        try:
                            await client.send(data)
                        except:
                            disconnected.add(client)
                    
                    # Remove disconnected clients
                    self.websocket_clients -= disconnected
                
                await asyncio.sleep(1)
        
        async def main():
            """Main WebSocket server loop."""
            async with websockets.serve(handler, "localhost", port):
                await broadcast_metrics()
        
        asyncio.run(main())
    
    def record_metric(self, metric_name: str, value: float, 
                     tags: Optional[Dict[str, str]] = None):
        """
        Record a metric value.
        
        Args:
            metric_name: Name of the metric
            value: Metric value
            tags: Optional tags
        """
        snapshot = MetricSnapshot(
            timestamp=datetime.now(),
            metric_name=metric_name,
            value=value,
            tags=tags or {}
        )
        
        self.metrics_buffer.append(snapshot)
        
        # Update Prometheus metrics
        if metric_name == 'training_reward':
            training_rewards.labels(
                circuit=tags.get('circuit', 'unknown'),
                algorithm=tags.get('algorithm', 'unknown')
            ).observe(value)
        elif metric_name == 'model_performance':
            model_performance.labels(
                metric=tags.get('metric', 'unknown'),
                circuit=tags.get('circuit', 'unknown')
            ).set(value)
    
    def get_metrics_dataframe(self, metric_name: Optional[str] = None,
                             last_n_minutes: Optional[int] = None) -> pd.DataFrame:
        """
        Get metrics as DataFrame.
        
        Args:
            metric_name: Filter by metric name
            last_n_minutes: Get metrics from last N minutes
            
        Returns:
            DataFrame with metrics
        """
        metrics = list(self.metrics_buffer)
        
        if not metrics:
            return pd.DataFrame()
        
        # Convert to DataFrame
        df = pd.DataFrame([m.to_dict() for m in metrics])
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Filter by metric name
        if metric_name:
            df = df[df['metric_name'] == metric_name]
        
        # Filter by time
        if last_n_minutes:
            cutoff = datetime.now() - timedelta(minutes=last_n_minutes)
            df = df[df['timestamp'] >= cutoff]
        
        return df
    
    def stop(self):
        """Stop monitoring."""
        self.stop_monitoring.set()
        if self.monitoring_thread:
            self.monitoring_thread.join()


class ABTestFramework:
    """A/B testing framework for comparing strategies and models."""
    
    def __init__(self):
        """Initialize A/B testing framework."""
        self.active_tests = {}
        self.test_results = {}
        
    def create_test(self, test_id: str, variant_a: Dict[str, Any], 
                    variant_b: Dict[str, Any], config: Dict[str, Any]) -> str:
        """
        Create a new A/B test.
        
        Args:
            test_id: Unique test identifier
            variant_a: Configuration for variant A
            variant_b: Configuration for variant B
            config: Test configuration (duration, metrics, etc.)
            
        Returns:
            Test ID
        """
        self.active_tests[test_id] = {
            'id': test_id,
            'variant_a': variant_a,
            'variant_b': variant_b,
            'config': config,
            'start_time': datetime.now(),
            'status': 'running',
            'results_a': [],
            'results_b': []
        }
        
        logger.info(f"Created A/B test: {test_id}")
        return test_id
    
    def record_result(self, test_id: str, variant: str, metrics: Dict[str, float]):
        """
        Record results for a test variant.
        
        Args:
            test_id: Test identifier
            variant: 'a' or 'b'
            metrics: Performance metrics
        """
        if test_id not in self.active_tests:
            raise ValueError(f"Test not found: {test_id}")
        
        test = self.active_tests[test_id]
        
        if variant == 'a':
            test['results_a'].append(metrics)
        elif variant == 'b':
            test['results_b'].append(metrics)
        else:
            raise ValueError(f"Invalid variant: {variant}")
    
    def analyze_test(self, test_id: str) -> Dict[str, Any]:
        """
        Analyze A/B test results.
        
        Args:
            test_id: Test identifier
            
        Returns:
            Analysis results
        """
        if test_id not in self.active_tests:
            raise ValueError(f"Test not found: {test_id}")
        
        test = self.active_tests[test_id]
        
        # Convert results to DataFrames
        df_a = pd.DataFrame(test['results_a'])
        df_b = pd.DataFrame(test['results_b'])
        
        analysis = {
            'test_id': test_id,
            'duration': (datetime.now() - test['start_time']).total_seconds(),
            'sample_size_a': len(df_a),
            'sample_size_b': len(df_b),
            'metrics': {}
        }
        
        # Analyze each metric
        for metric in df_a.columns:
            if metric in df_b.columns:
                from scipy import stats
                
                # Calculate statistics
                mean_a = df_a[metric].mean()
                mean_b = df_b[metric].mean()
                std_a = df_a[metric].std()
                std_b = df_b[metric].std()
                
                # Perform t-test
                t_stat, p_value = stats.ttest_ind(df_a[metric], df_b[metric])
                
                # Calculate effect size (Cohen's d)
                pooled_std = np.sqrt((std_a**2 + std_b**2) / 2)
                effect_size = (mean_b - mean_a) / pooled_std if pooled_std > 0 else 0
                
                # Determine winner
                if p_value < 0.05:
                    winner = 'B' if mean_b > mean_a else 'A'
                    significant = True
                else:
                    winner = 'No significant difference'
                    significant = False
                
                analysis['metrics'][metric] = {
                    'mean_a': mean_a,
                    'mean_b': mean_b,
                    'std_a': std_a,
                    'std_b': std_b,
                    'difference': mean_b - mean_a,
                    'relative_improvement': ((mean_b - mean_a) / mean_a * 100) if mean_a != 0 else 0,
                    't_statistic': t_stat,
                    'p_value': p_value,
                    'effect_size': effect_size,
                    'significant': significant,
                    'winner': winner
                }
        
        # Store results
        self.test_results[test_id] = analysis
        
        return analysis
    
    def get_test_status(self, test_id: str) -> Dict[str, Any]:
        """
        Get current status of a test.
        
        Args:
            test_id: Test identifier
            
        Returns:
            Test status
        """
        if test_id not in self.active_tests:
            raise ValueError(f"Test not found: {test_id}")
        
        test = self.active_tests[test_id]
        
        return {
            'id': test_id,
            'status': test['status'],
            'start_time': test['start_time'].isoformat(),
            'duration': (datetime.now() - test['start_time']).total_seconds(),
            'samples_a': len(test['results_a']),
            'samples_b': len(test['results_b'])
        }


class DashboardApp:
    """Interactive dashboard for monitoring and visualization."""
    
    def __init__(self, monitor: RealtimeMonitor):
        """
        Initialize dashboard application.
        
        Args:
            monitor: RealtimeMonitor instance
        """
        self.monitor = monitor
        self.app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
        self._setup_layout()
        self._setup_callbacks()
    
    def _setup_layout(self):
        """Setup dashboard layout."""
        self.app.layout = dbc.Container([
            dbc.Row([
                dbc.Col([
                    html.H1("🏎️ F1 Strategy Optimizer Monitor", className="text-center mb-4"),
                ])
            ]),
            
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4("Training Progress"),
                            dcc.Graph(id='training-progress-graph'),
                            dcc.Interval(id='interval-training', interval=2000)
                        ])
                    ])
                ], width=6),
                
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4("Model Performance"),
                            dcc.Graph(id='performance-graph'),
                            dcc.Interval(id='interval-performance', interval=5000)
                        ])
                    ])
                ], width=6)
            ], className="mb-4"),
            
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4("Real-time Metrics"),
                            html.Div(id='realtime-metrics'),
                            dcc.Interval(id='interval-metrics', interval=1000)
                        ])
                    ])
                ], width=4),
                
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4("A/B Test Results"),
                            html.Div(id='ab-test-results'),
                            dcc.Interval(id='interval-ab', interval=10000)
                        ])
                    ])
                ], width=4),
                
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4("System Health"),
                            html.Div(id='system-health'),
                            dcc.Interval(id='interval-health', interval=3000)
                        ])
                    ])
                ], width=4)
            ])
        ], fluid=True)
    
    def _setup_callbacks(self):
        """Setup dashboard callbacks."""
        
        @self.app.callback(
            Output('training-progress-graph', 'figure'),
            Input('interval-training', 'n_intervals')
        )
        def update_training_progress(n):
            """Update training progress graph."""
            df = self.monitor.get_metrics_dataframe(
                metric_name='training_reward',
                last_n_minutes=30
            )
            
            if df.empty:
                return go.Figure()
            
            fig = go.Figure()
            
            # Group by circuit and algorithm
            for (circuit, algorithm), group in df.groupby(['tags']):
                fig.add_trace(go.Scatter(
                    x=group['timestamp'],
                    y=group['value'],
                    mode='lines',
                    name=f"{circuit} - {algorithm}"
                ))
            
            fig.update_layout(
                title="Training Rewards Over Time",
                xaxis_title="Time",
                yaxis_title="Reward",
                hovermode='x unified'
            )
            
            return fig
        
        @self.app.callback(
            Output('performance-graph', 'figure'),
            Input('interval-performance', 'n_intervals')
        )
        def update_performance_graph(n):
            """Update performance metrics graph."""
            df = self.monitor.get_metrics_dataframe(
                metric_name='model_performance',
                last_n_minutes=60
            )
            
            if df.empty:
                return go.Figure()
            
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=("Win Rate", "Podium Rate", "Mean Position", "Consistency")
            )
            
            metrics = ['win_rate', 'podium_rate', 'mean_position', 'consistency']
            positions = [(1, 1), (1, 2), (2, 1), (2, 2)]
            
            for metric, (row, col) in zip(metrics, positions):
                metric_df = df[df['tags'].apply(lambda x: x.get('metric') == metric)]
                
                if not metric_df.empty:
                    fig.add_trace(
                        go.Scatter(
                            x=metric_df['timestamp'],
                            y=metric_df['value'],
                            mode='lines+markers',
                            name=metric
                        ),
                        row=row, col=col
                    )
            
            fig.update_layout(height=600, showlegend=False)
            return fig
        
        @self.app.callback(
            Output('realtime-metrics', 'children'),
            Input('interval-metrics', 'n_intervals')
        )
        def update_realtime_metrics(n):
            """Update real-time metrics display."""
            latest_metrics = list(self.monitor.metrics_buffer)[-5:]
            
            if not latest_metrics:
                return html.Div("No metrics available")
            
            metrics_cards = []
            for metric in latest_metrics:
                card = dbc.Card([
                    dbc.CardBody([
                        html.H6(metric.metric_name),
                        html.H4(f"{metric.value:.2f}"),
                        html.Small(metric.timestamp.strftime("%H:%M:%S"))
                    ])
                ], className="mb-2")
                metrics_cards.append(card)
            
            return html.Div(metrics_cards)
    
    def run(self, port: int = 8050, debug: bool = False):
        """
        Run the dashboard.
        
        Args:
            port: Dashboard port
            debug: Debug mode
        """
        self.app.run_server(port=port, debug=debug)


class TensorBoardIntegration:
    """Enhanced TensorBoard integration for training visualization."""
    
    def __init__(self, log_dir: Path):
        """
        Initialize TensorBoard integration.
        
        Args:
            log_dir: Directory for TensorBoard logs
        """
        self.log_dir = log_dir
        self.writers = {}
        
    def get_writer(self, run_name: str):
        """
        Get or create a TensorBoard writer.
        
        Args:
            run_name: Name of the run
            
        Returns:
            SummaryWriter instance
        """
        if run_name not in self.writers:
            from torch.utils.tensorboard import SummaryWriter
            writer_dir = self.log_dir / run_name
            self.writers[run_name] = SummaryWriter(str(writer_dir))
        
        return self.writers[run_name]
    
    def log_training_metrics(self, run_name: str, step: int, metrics: Dict[str, float]):
        """
        Log training metrics to TensorBoard.
        
        Args:
            run_name: Name of the run
            step: Training step
            metrics: Metrics to log
        """
        writer = self.get_writer(run_name)
        
        for metric_name, value in metrics.items():
            writer.add_scalar(f"training/{metric_name}", value, step)
    
    def log_evaluation_metrics(self, run_name: str, step: int, metrics: Dict[str, float]):
        """
        Log evaluation metrics to TensorBoard.
        
        Args:
            run_name: Name of the run
            step: Training step
            metrics: Metrics to log
        """
        writer = self.get_writer(run_name)
        
        for metric_name, value in metrics.items():
            writer.add_scalar(f"evaluation/{metric_name}", value, step)
    
    def log_hyperparameters(self, run_name: str, hparams: Dict[str, Any], metrics: Dict[str, float]):
        """
        Log hyperparameters and metrics.
        
        Args:
            run_name: Name of the run
            hparams: Hyperparameters
            metrics: Final metrics
        """
        writer = self.get_writer(run_name)
        writer.add_hparams(hparams, metrics)
    
    def log_model_graph(self, run_name: str, model, input_example):
        """
        Log model architecture graph.
        
        Args:
            run_name: Name of the run
            model: Model to log
            input_example: Example input
        """
        writer = self.get_writer(run_name)
        writer.add_graph(model, input_example)
    
    def log_distributions(self, run_name: str, step: int, distributions: Dict[str, np.ndarray]):
        """
        Log weight/activation distributions.
        
        Args:
            run_name: Name of the run
            step: Training step
            distributions: Distributions to log
        """
        writer = self.get_writer(run_name)
        
        for name, values in distributions.items():
            writer.add_histogram(name, values, step)
    
    def close(self):
        """Close all writers."""
        for writer in self.writers.values():
            writer.close()


class PerformanceProfiler:
    """Performance profiling for optimization."""
    
    def __init__(self):
        """Initialize performance profiler."""
        self.profiles = {}
        
    def profile_function(self, func: Callable, *args, **kwargs) -> Tuple[Any, Dict[str, float]]:
        """
        Profile a function execution.
        
        Args:
            func: Function to profile
            *args: Function arguments
            **kwargs: Function keyword arguments
            
        Returns:
            Tuple of (result, profile_data)
        """
        import cProfile
        import pstats
        from io import StringIO
        
        profiler = cProfile.Profile()
        profiler.enable()
        
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        
        profiler.disable()
        
        # Get profile statistics
        stream = StringIO()
        stats = pstats.Stats(profiler, stream=stream)
        stats.sort_stats('cumulative')
        
        profile_data = {
            'total_time': end_time - start_time,
            'function_name': func.__name__,
            'n_calls': stats.total_calls,
            'primitive_calls': stats.prim_calls
        }
        
        # Store profile
        self.profiles[func.__name__] = profile_data
        
        return result, profile_data
    
    def get_bottlenecks(self, top_n: int = 10) -> List[Dict[str, Any]]:
        """
        Get top performance bottlenecks.
        
        Args:
            top_n: Number of top bottlenecks to return
            
        Returns:
            List of bottleneck information
        """
        bottlenecks = sorted(
            self.profiles.items(),
            key=lambda x: x[1]['total_time'],
            reverse=True
        )[:top_n]
        
        return [
            {
                'function': name,
                'total_time': data['total_time'],
                'n_calls': data['n_calls']
            }
            for name, data in bottlenecks
        ]
