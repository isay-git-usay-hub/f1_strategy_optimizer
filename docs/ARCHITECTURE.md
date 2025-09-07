# F1 Strategy Optimizer - System Architecture

## Table of Contents
1. [System Overview](#system-overview)
2. [Architecture Diagram](#architecture-diagram)
3. [Component Details](#component-details)
4. [Data Flow](#data-flow)
5. [Technology Stack](#technology-stack)
6. [Deployment Architecture](#deployment-architecture)
7. [Security Architecture](#security-architecture)
8. [Scalability Considerations](#scalability-considerations)

## System Overview

The F1 Strategy Optimizer is a production-grade machine learning system designed to optimize Formula 1 race strategies using reinforcement learning. The system employs a microservices architecture with clear separation of concerns between training, inference, and serving components.

## Architecture Diagram

```mermaid
graph TB
    subgraph "Client Layer"
        WEB[Web UI - Streamlit]
        CLI[CLI Tool]
        API_CLIENT[API Clients]
    end
    
    subgraph "API Gateway Layer"
        GATEWAY[API Gateway - FastAPI]
        AUTH[Authentication Service]
        RATE_LIMIT[Rate Limiter]
    end
    
    subgraph "Application Services"
        TRAIN_SVC[Training Service]
        SIM_SVC[Simulation Service]
        EVAL_SVC[Evaluation Service]
        MODEL_SVC[Model Service]
    end
    
    subgraph "ML Pipeline"
        ENV[F1 Environment]
        AGENTS[RL Agents]
        OPTUNA[Hyperparameter Optimizer]
        MLFLOW[MLflow Tracking]
    end
    
    subgraph "Data Layer"
        POSTGRES[(PostgreSQL)]
        REDIS[(Redis Cache)]
        S3[Model Storage]
        FASTF1[FastF1 Data API]
    end
    
    subgraph "Infrastructure"
        DOCKER[Docker Containers]
        K8S[Kubernetes]
        MONITORING[Prometheus/Grafana]
    end
    
    WEB --> GATEWAY
    CLI --> GATEWAY
    API_CLIENT --> GATEWAY
    
    GATEWAY --> AUTH
    GATEWAY --> RATE_LIMIT
    
    GATEWAY --> TRAIN_SVC
    GATEWAY --> SIM_SVC
    GATEWAY --> EVAL_SVC
    GATEWAY --> MODEL_SVC
    
    TRAIN_SVC --> ENV
    TRAIN_SVC --> AGENTS
    TRAIN_SVC --> OPTUNA
    TRAIN_SVC --> MLFLOW
    
    SIM_SVC --> ENV
    SIM_SVC --> AGENTS
    
    EVAL_SVC --> ENV
    EVAL_SVC --> AGENTS
    
    MODEL_SVC --> S3
    MODEL_SVC --> REDIS
    
    ENV --> FASTF1
    
    TRAIN_SVC --> POSTGRES
    SIM_SVC --> POSTGRES
    EVAL_SVC --> POSTGRES
    
    TRAIN_SVC --> REDIS
    SIM_SVC --> REDIS
    
    MLFLOW --> POSTGRES
    
    DOCKER --> K8S
    K8S --> MONITORING
```

## Component Details

### 1. Client Layer

#### Web UI (Streamlit)
- **Purpose**: User-friendly interface for non-technical users
- **Features**:
  - Real-time training visualization
  - Interactive simulation controls
  - Performance dashboards
  - Strategy comparison tools
- **Technology**: Streamlit, Plotly, WebSocket

#### CLI Tool
- **Purpose**: Command-line interface for automation and scripting
- **Features**:
  - Batch training operations
  - Automated testing
  - CI/CD integration
- **Technology**: Python Click, Rich

### 2. API Gateway Layer

#### API Gateway (FastAPI)
- **Purpose**: Central entry point for all client requests
- **Features**:
  - Request routing
  - Response aggregation
  - Protocol translation
  - API versioning
- **Endpoints**:
  - `/train` - Start training job
  - `/simulate` - Run race simulation
  - `/evaluate` - Evaluate model performance
  - `/models` - Model management
  - `/tasks` - Task status monitoring

#### Authentication Service
- **Purpose**: Secure access control
- **Features**:
  - JWT token authentication
  - OAuth2 integration
  - Role-based access control (RBAC)
  - API key management

#### Rate Limiter
- **Purpose**: Prevent API abuse
- **Features**:
  - Request throttling
  - Quota management
  - DDoS protection
  - Fair usage policies

### 3. Application Services

#### Training Service
- **Purpose**: Manage RL agent training
- **Features**:
  - Multi-algorithm support (PPO, A2C, SAC, TD3)
  - Distributed training
  - Hyperparameter optimization
  - Curriculum learning
  - Transfer learning
- **Components**:
  ```python
  class TrainingService:
      def train_agent(circuit, algorithm, hyperparameters)
      def optimize_hyperparameters(circuit, n_trials)
      def curriculum_training(stages)
      def transfer_learning(source_model, target_circuit)
  ```

#### Simulation Service
- **Purpose**: Run race simulations
- **Features**:
  - Multi-scenario testing
  - Monte Carlo simulations
  - Weather variations
  - Opponent modeling
- **Components**:
  ```python
  class SimulationService:
      def simulate_race(circuit, model, conditions)
      def monte_carlo_simulation(n_simulations)
      def scenario_testing(scenarios)
      def opponent_simulation(grid_positions)
  ```

#### Evaluation Service
- **Purpose**: Model validation and benchmarking
- **Features**:
  - Cross-validation
  - A/B testing
  - Performance metrics
  - Statistical analysis
- **Components**:
  ```python
  class EvaluationService:
      def validate_model(model, test_data)
      def cross_validation(n_folds)
      def ab_test(model_a, model_b)
      def calculate_metrics(results)
  ```

#### Model Service
- **Purpose**: Model lifecycle management
- **Features**:
  - Model versioning
  - Model registry
  - Deployment management
  - Rollback capabilities
- **Components**:
  ```python
  class ModelService:
      def register_model(model, metadata)
      def deploy_model(model_id, environment)
      def rollback_model(environment, version)
      def get_model_metrics(model_id)
  ```

### 4. ML Pipeline

#### F1 Environment (Gymnasium)
- **Purpose**: Race simulation environment
- **State Space**: 18-dimensional observation
  - Current lap, total laps
  - Tire compound, age, wear
  - Fuel load
  - Track position, gaps
  - Weather conditions
  - Safety car status
- **Action Space**: MultiDiscrete [2, 3, 11]
  - Pit decision
  - Tire choice
  - Pace mode

#### RL Agents
- **Algorithms**:
  - PPO (Proximal Policy Optimization)
  - A2C (Advantage Actor-Critic)
  - SAC (Soft Actor-Critic)
  - TD3 (Twin Delayed DDPG)
- **Features**:
  - Custom reward shaping
  - Experience replay
  - Target networks
  - Entropy regularization

#### Hyperparameter Optimizer (Optuna)
- **Purpose**: Automated hyperparameter tuning
- **Features**:
  - Bayesian optimization
  - Pruning strategies
  - Parallel trials
  - Visualization

#### MLflow Tracking
- **Purpose**: Experiment tracking and model registry
- **Features**:
  - Parameter logging
  - Metric tracking
  - Artifact storage
  - Model versioning

### 5. Data Layer

#### PostgreSQL Database
- **Schema**:
  ```sql
  -- Training runs
  CREATE TABLE training_runs (
      id UUID PRIMARY KEY,
      circuit VARCHAR(50),
      algorithm VARCHAR(20),
      hyperparameters JSONB,
      metrics JSONB,
      created_at TIMESTAMP,
      updated_at TIMESTAMP
  );
  
  -- Simulation results
  CREATE TABLE simulation_results (
      id UUID PRIMARY KEY,
      model_id UUID,
      circuit VARCHAR(50),
      conditions JSONB,
      results JSONB,
      created_at TIMESTAMP
  );
  
  -- Models
  CREATE TABLE models (
      id UUID PRIMARY KEY,
      name VARCHAR(100),
      version VARCHAR(20),
      algorithm VARCHAR(20),
      performance_metrics JSONB,
      file_path VARCHAR(500),
      created_at TIMESTAMP
  );
  ```

#### Redis Cache
- **Purpose**: High-performance caching
- **Use Cases**:
  - Session management
  - Task queue
  - Real-time metrics
  - Model predictions cache

#### Model Storage (S3-compatible)
- **Purpose**: Centralized model storage
- **Structure**:
  ```
  /models
    /circuit_name
      /algorithm
        /version
          - model.zip
          - metadata.json
          - metrics.json
  ```

## Data Flow

### Training Flow
```mermaid
sequenceDiagram
    participant Client
    participant API
    participant TrainService
    participant Environment
    participant MLflow
    participant Storage
    
    Client->>API: POST /train
    API->>TrainService: Start training job
    TrainService->>Environment: Initialize env
    
    loop Training Episodes
        TrainService->>Environment: Step through environment
        Environment-->>TrainService: State, Reward
        TrainService->>MLflow: Log metrics
    end
    
    TrainService->>Storage: Save model
    TrainService->>MLflow: Register model
    TrainService-->>API: Training complete
    API-->>Client: Task ID & status
```

### Simulation Flow
```mermaid
sequenceDiagram
    participant Client
    participant API
    participant SimService
    participant ModelService
    participant Environment
    participant Cache
    
    Client->>API: POST /simulate
    API->>SimService: Start simulation
    SimService->>ModelService: Load model
    ModelService->>Cache: Check cache
    
    alt Model in cache
        Cache-->>ModelService: Return model
    else Model not in cache
        ModelService->>Storage: Load model
        Storage-->>ModelService: Model data
        ModelService->>Cache: Store in cache
    end
    
    ModelService-->>SimService: Model loaded
    
    loop Simulation Episodes
        SimService->>Environment: Run episode
        Environment-->>SimService: Results
    end
    
    SimService-->>API: Simulation results
    API-->>Client: Results & visualization
```

## Technology Stack

### Core Technologies
- **Language**: Python 3.11+
- **ML Framework**: Stable-Baselines3, PyTorch
- **Web Framework**: FastAPI, Streamlit
- **Database**: PostgreSQL 15, Redis 7
- **Container**: Docker, Docker Compose
- **Orchestration**: Kubernetes

### ML/Data Science
- **RL Library**: Stable-Baselines3
- **Environment**: Gymnasium
- **Data Processing**: Pandas, NumPy
- **F1 Data**: FastF1
- **Optimization**: Optuna
- **Tracking**: MLflow
- **Visualization**: Plotly, Matplotlib

### Infrastructure
- **Monitoring**: Prometheus, Grafana
- **Logging**: ELK Stack (Elasticsearch, Logstash, Kibana)
- **CI/CD**: GitHub Actions
- **Testing**: Pytest, Locust
- **Documentation**: Sphinx, MkDocs

## Deployment Architecture

### Development Environment
```yaml
version: '3.8'
services:
  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - ENVIRONMENT=development
    volumes:
      - ./src:/app/src
      - ./models:/app/models
```

### Production Environment (Kubernetes)
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: f1-optimizer-api
spec:
  replicas: 3
  selector:
    matchLabels:
      app: f1-optimizer-api
  template:
    metadata:
      labels:
        app: f1-optimizer-api
    spec:
      containers:
      - name: api
        image: f1-optimizer:latest
        ports:
        - containerPort: 8000
        env:
        - name: ENVIRONMENT
          value: "production"
        resources:
          requests:
            memory: "2Gi"
            cpu: "1000m"
          limits:
            memory: "4Gi"
            cpu: "2000m"
```

### Scaling Strategy
- **Horizontal Scaling**: API and simulation services
- **Vertical Scaling**: Training services (GPU nodes)
- **Auto-scaling**: Based on CPU/memory metrics
- **Load Balancing**: NGINX or cloud provider LB

## Security Architecture

### Authentication & Authorization
- **JWT Tokens**: Short-lived access tokens
- **Refresh Tokens**: Long-lived refresh tokens
- **API Keys**: For service-to-service communication
- **RBAC**: Role-based access control

### Data Security
- **Encryption at Rest**: Database encryption
- **Encryption in Transit**: TLS 1.3
- **Secrets Management**: HashiCorp Vault or cloud KMS
- **Data Anonymization**: PII removal from logs

### Network Security
- **Firewall Rules**: Restrictive ingress/egress
- **VPC/Subnet Isolation**: Private subnets for services
- **API Gateway**: Single entry point
- **DDoS Protection**: CloudFlare or AWS Shield

### Compliance
- **GDPR**: Data protection compliance
- **Audit Logging**: All API access logged
- **Data Retention**: Configurable retention policies
- **Right to Deletion**: User data deletion API

## Scalability Considerations

### Performance Targets
- **API Response Time**: < 200ms (p95)
- **Training Throughput**: 1M steps/hour
- **Simulation Throughput**: 1000 races/minute
- **Concurrent Users**: 10,000

### Bottlenecks & Solutions
1. **Training Compute**
   - Solution: GPU cluster with distributed training
   
2. **Database Queries**
   - Solution: Read replicas, query optimization, caching
   
3. **Model Loading**
   - Solution: Model caching, lazy loading, CDN

4. **Real-time Updates**
   - Solution: WebSocket connections, Server-Sent Events

### Monitoring & Alerting
- **Metrics**:
  - API latency and throughput
  - Model performance metrics
  - Resource utilization
  - Error rates
  
- **Alerts**:
  - High error rate (> 1%)
  - High latency (> 500ms)
  - Low model performance
  - Resource exhaustion

### Disaster Recovery
- **Backup Strategy**: Daily database backups
- **Model Versioning**: All models versioned and stored
- **Rollback Plan**: Quick rollback to previous version
- **RTO/RPO**: 1 hour / 15 minutes

## Future Enhancements

### Short-term (3 months)
- GraphQL API support
- Real-time telemetry integration
- Mobile application
- Enhanced caching strategies

### Medium-term (6 months)
- Multi-region deployment
- Federated learning
- Real-time strategy updates during race
- Advanced opponent modeling

### Long-term (12 months)
- Edge deployment for trackside systems
- Integration with team telemetry systems
- Predictive maintenance features
- Full grid simulation (20 cars)
