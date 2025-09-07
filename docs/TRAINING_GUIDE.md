# F1 Strategy Optimizer - Training Guidelines

## Table of Contents
1. [Quick Start](#quick-start)
2. [Training Best Practices](#training-best-practices)
3. [Hyperparameter Tuning](#hyperparameter-tuning)
4. [Performance Benchmarks](#performance-benchmarks)
5. [Advanced Techniques](#advanced-techniques)
6. [Troubleshooting](#troubleshooting)

## Quick Start

### Basic Training Command
```bash
# Train a PPO agent for Silverstone
python main.py --mode train --circuit silverstone --episodes 1000

# Train with specific algorithm
python main.py --mode train --circuit monaco --algorithm A2C --episodes 2000

# Train with hyperparameter optimization
python main.py --mode optimize --circuit spa --trials 100
```

### Using the API
```python
import requests

# Start training job
response = requests.post("http://localhost:8000/train", json={
    "circuit": "silverstone",
    "algorithm": "PPO",
    "episodes": 5000,
    "hyperparameters": {
        "learning_rate": 0.0003,
        "batch_size": 64,
        "n_epochs": 10
    }
})

task_id = response.json()["task_id"]

# Check training status
status = requests.get(f"http://localhost:8000/tasks/{task_id}")
print(status.json())
```

## Training Best Practices

### 1. Data Preparation

#### Circuit Selection
- **Start with simpler circuits**: Begin training on circuits like Silverstone or Barcelona
- **Progress to complex circuits**: Move to Monaco, Singapore after initial success
- **Circuit characteristics to consider**:
  - Track length and lap count
  - Number of corners
  - Overtaking difficulty
  - Weather variability

#### Environment Configuration
```python
# Recommended environment settings for training
env_config = {
    'max_laps': 70,
    'grid_size': 20,
    'tire_compounds': ['soft', 'medium', 'hard'],
    'weather_variation': 0.2,  # 20% chance of weather change
    'safety_car_probability': 0.15,  # 15% chance per race
    'random_events': True
}
```

### 2. Algorithm Selection

| Algorithm | Best For | Training Time | Sample Efficiency | Stability |
|-----------|----------|---------------|-------------------|-----------|
| **PPO** | General purpose, stable training | Medium | Good | Excellent |
| **A2C** | Fast training, simple strategies | Fast | Medium | Good |
| **SAC** | Continuous control, exploration | Slow | Excellent | Good |
| **TD3** | High-dimensional actions | Slow | Good | Very Good |

#### Recommended Starting Points
```python
# PPO - Best overall performance
ppo_config = {
    'learning_rate': 3e-4,
    'n_steps': 2048,
    'batch_size': 64,
    'n_epochs': 10,
    'gamma': 0.995,
    'gae_lambda': 0.95,
    'clip_range': 0.2,
    'ent_coef': 0.01
}

# A2C - Fast convergence
a2c_config = {
    'learning_rate': 7e-4,
    'n_steps': 5,
    'gamma': 0.99,
    'gae_lambda': 0.95,
    'ent_coef': 0.01,
    'vf_coef': 0.5
}
```

### 3. Training Duration

#### Episode Requirements by Goal
- **Basic Strategy Learning**: 1,000 - 2,000 episodes
- **Competitive Performance**: 5,000 - 10,000 episodes
- **Optimal Performance**: 20,000+ episodes

#### Training Timesteps Guidelines
```python
training_configs = {
    'quick_test': 100_000,      # 1-2 hours
    'standard': 1_000_000,      # 8-12 hours
    'thorough': 5_000_000,      # 2-3 days
    'optimal': 10_000_000       # 4-5 days
}
```

### 4. Reward Shaping

#### Effective Reward Weights
```python
optimal_rewards = {
    # Primary objectives (high weight)
    'position_improvement': 100.0,
    'win_bonus': 2000.0,
    'podium_bonus': 1000.0,
    
    # Secondary objectives (medium weight)
    'lap_time_performance': 50.0,
    'pit_timing_efficiency': 200.0,
    'tire_management_score': 150.0,
    
    # Penalties (negative)
    'pit_penalty': -200.0,
    'safety_violations': -500.0,
    'excessive_pit_stops': -150.0
}
```

#### Custom Reward Functions
```python
def custom_reward_function(info):
    """Example custom reward function."""
    reward = 0
    
    # Position-based rewards
    if info['position'] <= 3:
        reward += 500 * (4 - info['position'])
    elif info['position'] <= 10:
        reward += 100 * (11 - info['position'])
    
    # Strategy rewards
    if info['pit_stops'] == 2:  # Optimal pit stop count
        reward += 200
    
    # Tire management
    if info['tire_wear'] < 0.7 at pit:
        reward += 100  # Good tire preservation
    
    return reward
```

## Hyperparameter Tuning

### Automated Optimization with Optuna

```python
from src.f1_strategy_optimizer.hyperparameter_tuning import HyperparameterOptimizer

# Run hyperparameter optimization
optimizer = HyperparameterOptimizer(
    circuit="silverstone",
    algorithm="PPO",
    n_trials=100,
    n_evaluations=20
)

best_params = optimizer.optimize()
print(f"Best parameters: {best_params}")
```

### Key Hyperparameters to Tune

#### Learning Rate
- **Range**: 1e-5 to 1e-2 (log scale)
- **Impact**: Controls convergence speed
- **Tips**: Start with 3e-4, decrease if unstable

#### Batch Size
- **Range**: 16 to 256
- **Impact**: Affects gradient estimation
- **Tips**: Larger batches = more stable, slower

#### Discount Factor (Gamma)
- **Range**: 0.9 to 0.999
- **Impact**: Long-term reward consideration
- **Tips**: Higher for strategic planning

#### Entropy Coefficient
- **Range**: 0.0 to 0.1
- **Impact**: Exploration vs exploitation
- **Tips**: Higher for more exploration

### Hyperparameter Search Strategies

```python
# Grid Search (exhaustive)
param_grid = {
    'learning_rate': [1e-4, 3e-4, 1e-3],
    'batch_size': [32, 64, 128],
    'n_epochs': [5, 10, 20]
}

# Bayesian Optimization (efficient)
optuna_config = {
    'sampler': 'TPESampler',
    'pruner': 'HyperbandPruner',
    'n_startup_trials': 10,
    'n_trials': 100
}

# Random Search (baseline)
random_config = {
    'n_trials': 50,
    'param_distributions': {
        'learning_rate': ('loguniform', 1e-5, 1e-2),
        'batch_size': ('choice', [32, 64, 128, 256])
    }
}
```

## Performance Benchmarks

### Expected Performance Metrics

| Training Stage | Episodes | Mean Reward | Win Rate | Podium Rate | Points Rate |
|---------------|----------|-------------|----------|-------------|-------------|
| Early (Baseline) | 500 | -1000 | 0% | 5% | 20% |
| Learning | 2,000 | -200 | 2% | 15% | 40% |
| Competent | 5,000 | 500 | 5% | 25% | 60% |
| Advanced | 10,000 | 1500 | 10% | 40% | 75% |
| Expert | 20,000+ | 3000+ | 15%+ | 50%+ | 85%+ |

### Performance by Circuit

```python
circuit_benchmarks = {
    'monaco': {
        'difficulty': 'hard',
        'expected_win_rate': 8%,
        'optimal_stops': 1,
        'key_metric': 'track_position_retention'
    },
    'silverstone': {
        'difficulty': 'medium',
        'expected_win_rate': 12%,
        'optimal_stops': 2,
        'key_metric': 'tire_management'
    },
    'monza': {
        'difficulty': 'easy',
        'expected_win_rate': 15%,
        'optimal_stops': 1,
        'key_metric': 'pace_optimization'
    }
}
```

### Validation Metrics

```python
# Run comprehensive validation
from src.f1_strategy_optimizer.model_validation import ModelValidator

validator = ModelValidator(
    model_path="models/best_ppo_silverstone.zip",
    circuit="silverstone"
)

results = validator.validate_model(
    n_episodes=100,
    weather_conditions=['dry', 'wet', 'variable'],
    starting_positions=[1, 5, 10, 15, 20]
)

# Generate validation report
report_path = validator.generate_validation_report()
```

## Advanced Techniques

### 1. Curriculum Learning

```python
# Progressive difficulty training
curriculum_stages = [
    {
        'stage': 1,
        'episodes': 1000,
        'config': {
            'opponents': 'static',
            'weather': 'dry',
            'safety_car': False
        }
    },
    {
        'stage': 2,
        'episodes': 2000,
        'config': {
            'opponents': 'reactive',
            'weather': 'variable',
            'safety_car': True
        }
    },
    {
        'stage': 3,
        'episodes': 3000,
        'config': {
            'opponents': 'aggressive',
            'weather': 'dynamic',
            'safety_car': True,
            'mechanical_failures': True
        }
    }
]
```

### 2. Transfer Learning

```python
# Transfer from one circuit to another
def transfer_learning(source_circuit, target_circuit):
    # Load pre-trained model
    source_model = PPO.load(f"models/best_{source_circuit}.zip")
    
    # Create new environment
    target_env = F1StrategyEnv(circuit=target_circuit)
    
    # Fine-tune on new circuit
    source_model.set_env(target_env)
    source_model.learn(
        total_timesteps=1_000_000,  # Less than full training
        reset_num_timesteps=False
    )
    
    return source_model
```

### 3. Ensemble Methods

```python
# Combine multiple models for better performance
class EnsembleStrategy:
    def __init__(self, models):
        self.models = models
    
    def predict(self, observation):
        # Get predictions from all models
        predictions = [model.predict(observation)[0] for model in self.models]
        
        # Voting mechanism
        pit_decisions = [p[0] for p in predictions]
        tire_choices = [p[1] for p in predictions]
        pace_modes = [p[2] for p in predictions]
        
        # Majority vote
        action = [
            max(set(pit_decisions), key=pit_decisions.count),
            max(set(tire_choices), key=tire_choices.count),
            int(np.mean(pace_modes))
        ]
        
        return action
```

### 4. Multi-Agent Training

```python
# Train multiple agents simultaneously
def multi_agent_training(n_agents=5):
    envs = [F1StrategyEnv(starting_position=i+1) for i in range(n_agents)]
    vec_env = DummyVecEnv(envs)
    
    model = PPO(
        "MlpPolicy",
        vec_env,
        n_steps=2048 * n_agents,
        batch_size=64 * n_agents,
        verbose=1
    )
    
    model.learn(total_timesteps=10_000_000)
    return model
```

## Troubleshooting

### Common Issues and Solutions

#### 1. Poor Convergence
**Symptoms**: Reward not improving, high variance
**Solutions**:
- Reduce learning rate (try 1e-4 or lower)
- Increase batch size
- Add more training episodes
- Check reward scaling

#### 2. Overfitting
**Symptoms**: Good training performance, poor validation
**Solutions**:
- Add more environment randomization
- Use dropout in policy network
- Reduce model complexity
- Implement early stopping

#### 3. Unstable Training
**Symptoms**: Reward crashes suddenly
**Solutions**:
- Decrease learning rate
- Increase PPO clip range
- Use gradient clipping
- Check for reward bugs

#### 4. Slow Training
**Symptoms**: Training takes too long
**Solutions**:
- Use parallel environments
- Optimize environment step function
- Use GPU acceleration
- Reduce observation space dimensionality

### Debugging Tools

```python
# Enable detailed logging
import logging
logging.basicConfig(level=logging.DEBUG)

# Monitor training with TensorBoard
tensorboard --logdir ./tensorboard_logs

# Profile performance
import cProfile
import pstats

profiler = cProfile.Profile()
profiler.enable()
# ... training code ...
profiler.disable()
stats = pstats.Stats(profiler)
stats.sort_stats('cumulative')
stats.print_stats(20)
```

### Performance Monitoring

```python
# Real-time training monitoring
class TrainingMonitor(BaseCallback):
    def __init__(self, check_freq=1000):
        super().__init__()
        self.check_freq = check_freq
        
    def _on_step(self):
        if self.n_calls % self.check_freq == 0:
            # Log to MLflow
            mlflow.log_metrics({
                'episode_reward': self.locals['rewards'][-1],
                'learning_rate': self.model.learning_rate,
                'training_progress': self.n_calls / self.model._total_timesteps
            })
        return True
```

## Best Practices Summary

1. **Start Simple**: Begin with basic configurations and gradually increase complexity
2. **Monitor Everything**: Use TensorBoard, MLflow, and custom logging
3. **Validate Often**: Regular validation prevents overfitting
4. **Save Checkpoints**: Save models at regular intervals
5. **Document Experiments**: Keep detailed records of configurations and results
6. **Use Version Control**: Track code and configuration changes
7. **Leverage Cloud Resources**: Use GPU instances for faster training
8. **Implement CI/CD**: Automate training and deployment pipelines

## Additional Resources

- [Stable-Baselines3 Documentation](https://stable-baselines3.readthedocs.io/)
- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [FastF1 Documentation](https://docs.fastf1.dev/)
- [Optuna Documentation](https://optuna.readthedocs.io/)
- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
