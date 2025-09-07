"""
Load testing for F1 Strategy Optimizer API using Locust.

Run with:
    locust -f tests/load_test.py --host=http://localhost:8000
"""

from locust import HttpUser, task, between, TaskSet
import json
import random
import uuid
from datetime import datetime


class F1OptimzerAPIBehavior(TaskSet):
    """User behavior for load testing the F1 Optimizer API."""
    
    def on_start(self):
        """Initialize user session."""
        self.task_ids = []
        self.model_ids = []
        self.circuits = [
            'silverstone', 'monaco', 'spa', 'monza', 'suzuka',
            'bahrain', 'australia', 'imola', 'miami', 'spain'
        ]
        self.algorithms = ['PPO', 'A2C']
    
    @task(1)
    def health_check(self):
        """Test health check endpoint."""
        with self.client.get("/health", catch_response=True) as response:
            if response.status_code == 200:
                response.success()
            else:
                response.failure(f"Health check failed: {response.status_code}")
    
    @task(2)
    def get_circuits(self):
        """Test get circuits endpoint."""
        with self.client.get("/circuits", catch_response=True) as response:
            if response.status_code == 200:
                data = response.json()
                if 'circuits' in data:
                    response.success()
                else:
                    response.failure("Invalid response format")
            else:
                response.failure(f"Get circuits failed: {response.status_code}")
    
    @task(5)
    def start_training(self):
        """Test starting a training job."""
        circuit = random.choice(self.circuits)
        algorithm = random.choice(self.algorithms)
        
        payload = {
            "circuit": circuit,
            "algorithm": algorithm,
            "episodes": random.randint(100, 1000),
            "hyperparameters": {
                "learning_rate": random.uniform(0.0001, 0.001),
                "batch_size": random.choice([32, 64, 128]),
                "n_epochs": random.randint(5, 20)
            }
        }
        
        with self.client.post("/train", 
                              json=payload,
                              catch_response=True) as response:
            if response.status_code == 200:
                data = response.json()
                if 'task_id' in data:
                    self.task_ids.append(data['task_id'])
                    response.success()
                else:
                    response.failure("No task_id in response")
            else:
                response.failure(f"Training start failed: {response.status_code}")
    
    @task(4)
    def run_simulation(self):
        """Test running a simulation."""
        circuit = random.choice(self.circuits)
        weather = random.choice(['dry', 'wet', 'variable'])
        
        payload = {
            "circuit": circuit,
            "weather": weather,
            "episodes": random.randint(10, 100),
            "starting_position": random.randint(1, 20)
        }
        
        with self.client.post("/simulate",
                              json=payload,
                              catch_response=True) as response:
            if response.status_code == 200:
                data = response.json()
                if 'task_id' in data:
                    self.task_ids.append(data['task_id'])
                    response.success()
                else:
                    response.failure("No task_id in response")
            else:
                response.failure(f"Simulation start failed: {response.status_code}")
    
    @task(3)
    def evaluate_model(self):
        """Test model evaluation."""
        if not self.model_ids:
            # Create a dummy model ID if none exist
            self.model_ids.append(str(uuid.uuid4()))
        
        model_id = random.choice(self.model_ids)
        
        payload = {
            "model_id": model_id,
            "n_episodes": random.randint(10, 50),
            "test_conditions": ["dry", "wet"]
        }
        
        with self.client.post("/evaluate",
                              json=payload,
                              catch_response=True) as response:
            if response.status_code in [200, 202]:
                response.success()
            else:
                response.failure(f"Evaluation failed: {response.status_code}")
    
    @task(6)
    def check_task_status(self):
        """Test checking task status."""
        if not self.task_ids:
            # Create a dummy task ID if none exist
            self.task_ids.append(str(uuid.uuid4()))
        
        task_id = random.choice(self.task_ids)
        
        with self.client.get(f"/tasks/{task_id}",
                             catch_response=True) as response:
            if response.status_code in [200, 404]:
                response.success()
            else:
                response.failure(f"Task status check failed: {response.status_code}")
    
    @task(2)
    def get_models(self):
        """Test getting models list."""
        params = {
            "circuit": random.choice(self.circuits),
            "limit": 10,
            "offset": 0
        }
        
        with self.client.get("/models",
                             params=params,
                             catch_response=True) as response:
            if response.status_code == 200:
                data = response.json()
                if 'models' in data:
                    # Store model IDs for other tests
                    for model in data['models']:
                        if 'id' in model:
                            self.model_ids.append(model['id'])
                    response.success()
                else:
                    response.failure("Invalid response format")
            else:
                response.failure(f"Get models failed: {response.status_code}")
    
    @task(1)
    def get_model_details(self):
        """Test getting model details."""
        if not self.model_ids:
            self.model_ids.append(str(uuid.uuid4()))
        
        model_id = random.choice(self.model_ids)
        
        with self.client.get(f"/models/{model_id}",
                             catch_response=True) as response:
            if response.status_code in [200, 404]:
                response.success()
            else:
                response.failure(f"Get model details failed: {response.status_code}")
    
    @task(2)
    def get_training_metrics(self):
        """Test getting training metrics."""
        if not self.task_ids:
            self.task_ids.append(str(uuid.uuid4()))
        
        task_id = random.choice(self.task_ids)
        
        with self.client.get(f"/metrics/training/{task_id}",
                             catch_response=True) as response:
            if response.status_code in [200, 404]:
                response.success()
            else:
                response.failure(f"Get metrics failed: {response.status_code}")
    
    @task(1)
    def hyperparameter_optimization(self):
        """Test hyperparameter optimization endpoint."""
        circuit = random.choice(self.circuits)
        algorithm = random.choice(self.algorithms)
        
        payload = {
            "circuit": circuit,
            "algorithm": algorithm,
            "n_trials": random.randint(10, 50),
            "n_evaluations": random.randint(5, 20)
        }
        
        with self.client.post("/optimize",
                              json=payload,
                              catch_response=True) as response:
            if response.status_code in [200, 202]:
                response.success()
            else:
                response.failure(f"Optimization failed: {response.status_code}")


class WebsocketUser(TaskSet):
    """User behavior for WebSocket connections."""
    
    @task
    def connect_websocket(self):
        """Test WebSocket connection for real-time updates."""
        # Note: Locust doesn't natively support WebSocket
        # This is a placeholder for WebSocket testing
        # Use locust-plugins or custom implementation for actual WebSocket testing
        pass


class F1OptimizerUser(HttpUser):
    """Simulated user for load testing."""
    
    tasks = [F1OptimzerAPIBehavior]
    wait_time = between(1, 5)  # Wait 1-5 seconds between tasks
    
    def on_start(self):
        """Called when a simulated user starts."""
        # Simulate authentication if needed
        self.client.headers.update({
            'Content-Type': 'application/json',
            'User-Agent': f'LoadTest-{uuid.uuid4()}'
        })


class AdminUser(HttpUser):
    """Simulated admin user with different behavior."""
    
    wait_time = between(2, 10)
    
    @task(1)
    def health_check(self):
        """Admin health check."""
        self.client.get("/health")
    
    @task(2)
    def get_system_metrics(self):
        """Get system metrics."""
        self.client.get("/admin/metrics")
    
    @task(1)
    def get_active_tasks(self):
        """Get all active tasks."""
        self.client.get("/admin/tasks/active")
    
    @task(1)
    def cancel_task(self):
        """Cancel a random task."""
        task_id = str(uuid.uuid4())
        self.client.post(f"/admin/tasks/{task_id}/cancel")


class StressTestUser(HttpUser):
    """User for stress testing with aggressive behavior."""
    
    wait_time = between(0.1, 0.5)  # Very short wait times
    
    @task(10)
    def rapid_fire_requests(self):
        """Send rapid requests to stress the API."""
        endpoints = [
            "/health",
            "/circuits",
            f"/models/{uuid.uuid4()}",
            f"/tasks/{uuid.uuid4()}"
        ]
        
        endpoint = random.choice(endpoints)
        self.client.get(endpoint)
    
    @task(5)
    def heavy_computation(self):
        """Request heavy computation tasks."""
        payload = {
            "circuit": "monaco",
            "algorithm": "PPO",
            "episodes": 10000,  # Large number
            "hyperparameters": {
                "learning_rate": 0.0001,
                "batch_size": 256,
                "n_epochs": 50
            }
        }
        
        self.client.post("/train", json=payload)
    
    @task(2)
    def concurrent_simulations(self):
        """Start multiple simulations concurrently."""
        for _ in range(5):
            payload = {
                "circuit": random.choice(['monaco', 'silverstone', 'spa']),
                "weather": "variable",
                "episodes": 100
            }
            self.client.post("/simulate", json=payload)


# Custom scenarios for different testing phases
class SpikeTestScenario(HttpUser):
    """Scenario for spike testing."""
    
    wait_time = between(0.5, 2)
    
    def on_start(self):
        """Simulate sudden spike in users."""
        # This would be controlled by Locust's spawn rate
        pass
    
    @task
    def normal_usage(self):
        """Normal API usage during spike."""
        self.client.get("/health")
        self.client.get("/circuits")
        
        if random.random() < 0.3:  # 30% chance
            payload = {
                "circuit": "silverstone",
                "weather": "dry",
                "episodes": 50
            }
            self.client.post("/simulate", json=payload)


class EnduranceTestScenario(HttpUser):
    """Scenario for endurance/soak testing."""
    
    wait_time = between(5, 15)
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.request_count = 0
    
    @task
    def sustained_load(self):
        """Sustained load over long period."""
        self.request_count += 1
        
        # Mix of different operations
        operations = [
            lambda: self.client.get("/health"),
            lambda: self.client.get("/circuits"),
            lambda: self.client.get(f"/models?limit=10"),
            lambda: self.client.get(f"/tasks/{uuid.uuid4()}"),
            lambda: self.client.post("/simulate", json={
                "circuit": "monaco",
                "weather": "dry",
                "episodes": 10
            })
        ]
        
        operation = random.choice(operations)
        operation()
        
        # Log progress every 100 requests
        if self.request_count % 100 == 0:
            print(f"User completed {self.request_count} requests")


# Performance monitoring utilities
class PerformanceMonitor:
    """Monitor and analyze performance metrics."""
    
    @staticmethod
    def analyze_response_times(stats):
        """Analyze response time statistics."""
        percentiles = [50, 75, 90, 95, 99]
        analysis = {}
        
        for endpoint, data in stats.items():
            analysis[endpoint] = {
                'mean': data.get('mean', 0),
                'median': data.get('median', 0),
                'min': data.get('min', 0),
                'max': data.get('max', 0),
                'percentiles': {
                    p: data.get(f'p{p}', 0) for p in percentiles
                }
            }
        
        return analysis
    
    @staticmethod
    def check_sla_compliance(stats, sla_thresholds):
        """Check if performance meets SLA requirements."""
        violations = []
        
        for endpoint, threshold in sla_thresholds.items():
            if endpoint in stats:
                p95 = stats[endpoint].get('p95', 0)
                if p95 > threshold:
                    violations.append({
                        'endpoint': endpoint,
                        'threshold': threshold,
                        'actual': p95,
                        'violation_percentage': ((p95 - threshold) / threshold) * 100
                    })
        
        return violations


# SLA thresholds (in milliseconds)
SLA_THRESHOLDS = {
    '/health': 100,
    '/circuits': 200,
    '/train': 500,
    '/simulate': 500,
    '/evaluate': 500,
    '/tasks/*': 200,
    '/models': 300,
    '/models/*': 250
}
