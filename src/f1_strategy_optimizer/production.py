"""
Production Hardening Module.

This module provides production-ready features including rate limiting,
API quotas, model versioning, rollback capabilities, and comprehensive error handling.
"""

import logging
from typing import Dict, List, Any, Optional, Tuple, Callable
import asyncio
from datetime import datetime, timedelta
import json
import hashlib
import shutil
from pathlib import Path
from dataclasses import dataclass, asdict
from functools import wraps
import redis
import time
from collections import defaultdict
import traceback
from enum import Enum

from fastapi import HTTPException, Request, Response, status
from fastapi.middleware.base import BaseHTTPMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from .config import config
from .utils.logger import setup_logger

logger = setup_logger(__name__)


class ModelStatus(Enum):
    """Model deployment status."""
    PENDING = "pending"
    ACTIVE = "active"
    DEPRECATED = "deprecated"
    ARCHIVED = "archived"
    FAILED = "failed"


@dataclass
class ModelVersion:
    """Model version metadata."""
    version_id: str
    model_name: str
    algorithm: str
    circuit: str
    created_at: datetime
    status: ModelStatus
    performance_metrics: Dict[str, float]
    file_path: str
    checksum: str
    metadata: Dict[str, Any]
    
    def to_dict(self):
        """Convert to dictionary."""
        return {
            **asdict(self),
            'created_at': self.created_at.isoformat(),
            'status': self.status.value
        }


class RateLimiter:
    """Advanced rate limiting with Redis backend."""
    
    def __init__(self, redis_client: Optional[redis.Redis] = None):
        """
        Initialize rate limiter.
        
        Args:
            redis_client: Redis client instance
        """
        self.redis_client = redis_client or redis.Redis(
            host=config.redis.host,
            port=config.redis.port,
            db=config.redis.db,
            decode_responses=True
        )
        
        # Default rate limits
        self.default_limits = {
            'default': (100, 60),  # 100 requests per minute
            'training': (10, 3600),  # 10 training jobs per hour
            'simulation': (50, 60),  # 50 simulations per minute
            'evaluation': (20, 60),  # 20 evaluations per minute
            'admin': (1000, 60)  # 1000 requests per minute for admin
        }
    
    def check_rate_limit(self, key: str, limit: int, window: int) -> Tuple[bool, Dict[str, int]]:
        """
        Check if rate limit is exceeded.
        
        Args:
            key: Rate limit key (e.g., user ID or IP)
            limit: Maximum number of requests
            window: Time window in seconds
            
        Returns:
            Tuple of (allowed, rate_limit_info)
        """
        now = time.time()
        pipeline = self.redis_client.pipeline()
        
        # Use sliding window algorithm
        window_key = f"rate_limit:{key}:{int(now // window)}"
        
        pipeline.incr(window_key)
        pipeline.expire(window_key, window)
        
        results = pipeline.execute()
        current_count = results[0]
        
        allowed = current_count <= limit
        
        rate_limit_info = {
            'limit': limit,
            'remaining': max(0, limit - current_count),
            'reset': int(now // window + 1) * window
        }
        
        return allowed, rate_limit_info
    
    def get_limiter_decorator(self, endpoint_type: str = 'default'):
        """
        Get rate limiter decorator for endpoints.
        
        Args:
            endpoint_type: Type of endpoint
            
        Returns:
            Decorator function
        """
        limit, window = self.default_limits.get(endpoint_type, self.default_limits['default'])
        
        def decorator(func: Callable) -> Callable:
            @wraps(func)
            async def wrapper(request: Request, *args, **kwargs):
                # Get client identifier
                client_id = get_remote_address(request)
                
                # Check rate limit
                allowed, rate_info = self.check_rate_limit(
                    f"{endpoint_type}:{client_id}",
                    limit,
                    window
                )
                
                if not allowed:
                    raise HTTPException(
                        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                        detail="Rate limit exceeded",
                        headers={
                            'X-RateLimit-Limit': str(rate_info['limit']),
                            'X-RateLimit-Remaining': str(rate_info['remaining']),
                            'X-RateLimit-Reset': str(rate_info['reset'])
                        }
                    )
                
                # Add rate limit headers to response
                response = await func(request, *args, **kwargs)
                if isinstance(response, Response):
                    response.headers['X-RateLimit-Limit'] = str(rate_info['limit'])
                    response.headers['X-RateLimit-Remaining'] = str(rate_info['remaining'])
                    response.headers['X-RateLimit-Reset'] = str(rate_info['reset'])
                
                return response
            
            return wrapper
        return decorator


class APIQuotaManager:
    """API quota management system."""
    
    def __init__(self, redis_client: Optional[redis.Redis] = None):
        """
        Initialize quota manager.
        
        Args:
            redis_client: Redis client instance
        """
        self.redis_client = redis_client or redis.Redis(
            host=config.redis.host,
            port=config.redis.port,
            db=config.redis.db,
            decode_responses=True
        )
        
        # Default quotas (monthly)
        self.default_quotas = {
            'free': {
                'training_jobs': 10,
                'simulations': 100,
                'evaluations': 50,
                'api_calls': 10000
            },
            'pro': {
                'training_jobs': 100,
                'simulations': 1000,
                'evaluations': 500,
                'api_calls': 100000
            },
            'enterprise': {
                'training_jobs': -1,  # Unlimited
                'simulations': -1,
                'evaluations': -1,
                'api_calls': -1
            }
        }
    
    def get_user_tier(self, user_id: str) -> str:
        """
        Get user subscription tier.
        
        Args:
            user_id: User identifier
            
        Returns:
            User tier
        """
        tier = self.redis_client.get(f"user_tier:{user_id}")
        return tier or 'free'
    
    def check_quota(self, user_id: str, resource: str) -> Tuple[bool, Dict[str, Any]]:
        """
        Check if user has remaining quota.
        
        Args:
            user_id: User identifier
            resource: Resource type
            
        Returns:
            Tuple of (allowed, quota_info)
        """
        tier = self.get_user_tier(user_id)
        quotas = self.default_quotas[tier]
        
        if quotas[resource] == -1:  # Unlimited
            return True, {'limit': -1, 'used': 0, 'remaining': -1}
        
        # Get current month key
        now = datetime.now()
        month_key = f"quota:{user_id}:{resource}:{now.year}:{now.month}"
        
        # Get current usage
        current_usage = int(self.redis_client.get(month_key) or 0)
        
        # Check if within quota
        allowed = current_usage < quotas[resource]
        
        quota_info = {
            'limit': quotas[resource],
            'used': current_usage,
            'remaining': max(0, quotas[resource] - current_usage),
            'reset_date': (now.replace(day=1) + timedelta(days=32)).replace(day=1).isoformat()
        }
        
        return allowed, quota_info
    
    def increment_usage(self, user_id: str, resource: str, amount: int = 1):
        """
        Increment resource usage.
        
        Args:
            user_id: User identifier
            resource: Resource type
            amount: Amount to increment
        """
        now = datetime.now()
        month_key = f"quota:{user_id}:{resource}:{now.year}:{now.month}"
        
        # Increment usage
        self.redis_client.incrby(month_key, amount)
        
        # Set expiration to end of next month
        days_in_month = 32
        self.redis_client.expire(month_key, days_in_month * 24 * 3600)
    
    def get_usage_report(self, user_id: str) -> Dict[str, Any]:
        """
        Get usage report for user.
        
        Args:
            user_id: User identifier
            
        Returns:
            Usage report
        """
        tier = self.get_user_tier(user_id)
        quotas = self.default_quotas[tier]
        now = datetime.now()
        
        report = {
            'user_id': user_id,
            'tier': tier,
            'period': f"{now.year}-{now.month:02d}",
            'usage': {}
        }
        
        for resource in quotas:
            month_key = f"quota:{user_id}:{resource}:{now.year}:{now.month}"
            usage = int(self.redis_client.get(month_key) or 0)
            
            report['usage'][resource] = {
                'limit': quotas[resource],
                'used': usage,
                'remaining': max(0, quotas[resource] - usage) if quotas[resource] != -1 else -1,
                'percentage': (usage / quotas[resource] * 100) if quotas[resource] > 0 else 0
            }
        
        return report


class ModelVersionManager:
    """Model versioning and lifecycle management."""
    
    def __init__(self, models_dir: Optional[Path] = None):
        """
        Initialize model version manager.
        
        Args:
            models_dir: Directory for model storage
        """
        self.models_dir = models_dir or config.models_dir
        self.versions_file = self.models_dir / 'versions.json'
        self.versions = self._load_versions()
        
    def _load_versions(self) -> Dict[str, List[ModelVersion]]:
        """Load version history from file."""
        if self.versions_file.exists():
            with open(self.versions_file, 'r') as f:
                data = json.load(f)
                
            versions = defaultdict(list)
            for model_name, version_list in data.items():
                for v in version_list:
                    versions[model_name].append(ModelVersion(
                        version_id=v['version_id'],
                        model_name=v['model_name'],
                        algorithm=v['algorithm'],
                        circuit=v['circuit'],
                        created_at=datetime.fromisoformat(v['created_at']),
                        status=ModelStatus(v['status']),
                        performance_metrics=v['performance_metrics'],
                        file_path=v['file_path'],
                        checksum=v['checksum'],
                        metadata=v.get('metadata', {})
                    ))
            return dict(versions)
        return {}
    
    def _save_versions(self):
        """Save version history to file."""
        data = {
            model_name: [v.to_dict() for v in version_list]
            for model_name, version_list in self.versions.items()
        }
        
        with open(self.versions_file, 'w') as f:
            json.dump(data, f, indent=2)
    
    def register_model(self, model_path: str, model_name: str, 
                      algorithm: str, circuit: str,
                      performance_metrics: Dict[str, float],
                      metadata: Optional[Dict[str, Any]] = None) -> ModelVersion:
        """
        Register a new model version.
        
        Args:
            model_path: Path to model file
            model_name: Model name
            algorithm: Algorithm used
            circuit: Circuit trained on
            performance_metrics: Performance metrics
            metadata: Additional metadata
            
        Returns:
            ModelVersion object
        """
        # Calculate checksum
        with open(model_path, 'rb') as f:
            checksum = hashlib.sha256(f.read()).hexdigest()
        
        # Generate version ID
        timestamp = datetime.now()
        version_id = f"{model_name}_{timestamp.strftime('%Y%m%d_%H%M%S')}_{checksum[:8]}"
        
        # Create version directory
        version_dir = self.models_dir / model_name / version_id
        version_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy model file
        dest_path = version_dir / 'model.zip'
        shutil.copy2(model_path, dest_path)
        
        # Create version object
        version = ModelVersion(
            version_id=version_id,
            model_name=model_name,
            algorithm=algorithm,
            circuit=circuit,
            created_at=timestamp,
            status=ModelStatus.PENDING,
            performance_metrics=performance_metrics,
            file_path=str(dest_path),
            checksum=checksum,
            metadata=metadata or {}
        )
        
        # Store version
        if model_name not in self.versions:
            self.versions[model_name] = []
        self.versions[model_name].append(version)
        self._save_versions()
        
        logger.info(f"Registered model version: {version_id}")
        return version
    
    def activate_version(self, model_name: str, version_id: str):
        """
        Activate a model version.
        
        Args:
            model_name: Model name
            version_id: Version to activate
        """
        if model_name not in self.versions:
            raise ValueError(f"Model not found: {model_name}")
        
        # Deactivate current active version
        for v in self.versions[model_name]:
            if v.status == ModelStatus.ACTIVE:
                v.status = ModelStatus.DEPRECATED
        
        # Activate new version
        for v in self.versions[model_name]:
            if v.version_id == version_id:
                v.status = ModelStatus.ACTIVE
                break
        else:
            raise ValueError(f"Version not found: {version_id}")
        
        self._save_versions()
        logger.info(f"Activated model version: {version_id}")
    
    def rollback(self, model_name: str, target_version: Optional[str] = None):
        """
        Rollback to a previous model version.
        
        Args:
            model_name: Model name
            target_version: Target version (if None, rollback to previous)
        """
        if model_name not in self.versions:
            raise ValueError(f"Model not found: {model_name}")
        
        versions = self.versions[model_name]
        
        # Find current active version
        current_active = None
        for v in versions:
            if v.status == ModelStatus.ACTIVE:
                current_active = v
                break
        
        if not current_active:
            raise ValueError(f"No active version found for {model_name}")
        
        if target_version:
            # Rollback to specific version
            self.activate_version(model_name, target_version)
        else:
            # Rollback to previous version
            sorted_versions = sorted(versions, key=lambda x: x.created_at, reverse=True)
            
            for i, v in enumerate(sorted_versions):
                if v.version_id == current_active.version_id and i < len(sorted_versions) - 1:
                    previous = sorted_versions[i + 1]
                    self.activate_version(model_name, previous.version_id)
                    break
            else:
                raise ValueError("No previous version available for rollback")
        
        logger.info(f"Rolled back model: {model_name}")
    
    def get_active_version(self, model_name: str) -> Optional[ModelVersion]:
        """
        Get active version of a model.
        
        Args:
            model_name: Model name
            
        Returns:
            Active ModelVersion or None
        """
        if model_name not in self.versions:
            return None
        
        for v in self.versions[model_name]:
            if v.status == ModelStatus.ACTIVE:
                return v
        
        return None
    
    def get_version_history(self, model_name: str) -> List[ModelVersion]:
        """
        Get version history for a model.
        
        Args:
            model_name: Model name
            
        Returns:
            List of ModelVersion objects
        """
        return self.versions.get(model_name, [])
    
    def cleanup_old_versions(self, model_name: str, keep_last: int = 5):
        """
        Clean up old model versions.
        
        Args:
            model_name: Model name
            keep_last: Number of versions to keep
        """
        if model_name not in self.versions:
            return
        
        versions = sorted(
            self.versions[model_name],
            key=lambda x: x.created_at,
            reverse=True
        )
        
        # Keep active version and last N versions
        to_keep = set()
        for v in versions:
            if v.status == ModelStatus.ACTIVE:
                to_keep.add(v.version_id)
        
        for v in versions[:keep_last]:
            to_keep.add(v.version_id)
        
        # Archive old versions
        for v in versions:
            if v.version_id not in to_keep and v.status != ModelStatus.ARCHIVED:
                v.status = ModelStatus.ARCHIVED
                
                # Optionally delete file
                if Path(v.file_path).exists():
                    archive_dir = self.models_dir / 'archive' / model_name
                    archive_dir.mkdir(parents=True, exist_ok=True)
                    
                    archive_path = archive_dir / f"{v.version_id}.zip"
                    shutil.move(v.file_path, archive_path)
                    v.file_path = str(archive_path)
        
        self._save_versions()
        logger.info(f"Cleaned up old versions for {model_name}")


class ErrorHandler:
    """Comprehensive error handling and recovery."""
    
    def __init__(self):
        """Initialize error handler."""
        self.error_counts = defaultdict(int)
        self.error_history = deque(maxlen=1000)
        
    def handle_error(self, error: Exception, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Handle and log errors.
        
        Args:
            error: Exception that occurred
            context: Error context
            
        Returns:
            Error response
        """
        error_id = hashlib.sha256(
            f"{datetime.now().isoformat()}:{str(error)}".encode()
        ).hexdigest()[:16]
        
        error_info = {
            'error_id': error_id,
            'timestamp': datetime.now().isoformat(),
            'error_type': type(error).__name__,
            'error_message': str(error),
            'context': context,
            'traceback': traceback.format_exc()
        }
        
        # Log error
        logger.error(f"Error {error_id}: {error}", exc_info=True)
        
        # Store error
        self.error_history.append(error_info)
        self.error_counts[error_info['error_type']] += 1
        
        # Determine response based on error type
        if isinstance(error, ValueError):
            status_code = 400
            user_message = "Invalid input provided"
        elif isinstance(error, FileNotFoundError):
            status_code = 404
            user_message = "Resource not found"
        elif isinstance(error, PermissionError):
            status_code = 403
            user_message = "Permission denied"
        elif isinstance(error, TimeoutError):
            status_code = 408
            user_message = "Request timeout"
        else:
            status_code = 500
            user_message = "Internal server error"
        
        return {
            'error': True,
            'error_id': error_id,
            'message': user_message,
            'status_code': status_code,
            'details': str(error) if config.environment != 'production' else None
        }
    
    def get_error_statistics(self) -> Dict[str, Any]:
        """
        Get error statistics.
        
        Returns:
            Error statistics
        """
        return {
            'total_errors': sum(self.error_counts.values()),
            'error_types': dict(self.error_counts),
            'recent_errors': len(self.error_history),
            'most_common': max(self.error_counts.items(), key=lambda x: x[1])[0] if self.error_counts else None
        }


class CircuitBreaker:
    """Circuit breaker pattern for fault tolerance."""
    
    def __init__(self, failure_threshold: int = 5, 
                 recovery_timeout: int = 60,
                 expected_exception: type = Exception):
        """
        Initialize circuit breaker.
        
        Args:
            failure_threshold: Number of failures before opening
            recovery_timeout: Timeout before attempting recovery
            expected_exception: Exception type to catch
        """
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.expected_exception = expected_exception
        self.failure_count = 0
        self.last_failure_time = None
        self.state = 'closed'  # closed, open, half-open
        
    def call(self, func: Callable, *args, **kwargs) -> Any:
        """
        Call function with circuit breaker protection.
        
        Args:
            func: Function to call
            *args: Function arguments
            **kwargs: Function keyword arguments
            
        Returns:
            Function result
        """
        if self.state == 'open':
            if self.last_failure_time and \
               (datetime.now() - self.last_failure_time).seconds > self.recovery_timeout:
                self.state = 'half-open'
            else:
                raise Exception("Circuit breaker is open")
        
        try:
            result = func(*args, **kwargs)
            
            if self.state == 'half-open':
                self.state = 'closed'
                self.failure_count = 0
            
            return result
            
        except self.expected_exception as e:
            self.failure_count += 1
            self.last_failure_time = datetime.now()
            
            if self.failure_count >= self.failure_threshold:
                self.state = 'open'
                logger.warning(f"Circuit breaker opened for {func.__name__}")
            
            raise e


class HealthChecker:
    """System health checking."""
    
    def __init__(self):
        """Initialize health checker."""
        self.checks = {}
        
    def register_check(self, name: str, check_func: Callable[[], bool]):
        """
        Register a health check.
        
        Args:
            name: Check name
            check_func: Function that returns True if healthy
        """
        self.checks[name] = check_func
        
    def check_health(self) -> Dict[str, Any]:
        """
        Run all health checks.
        
        Returns:
            Health status
        """
        results = {}
        overall_healthy = True
        
        for name, check_func in self.checks.items():
            try:
                healthy = check_func()
                results[name] = {
                    'healthy': healthy,
                    'timestamp': datetime.now().isoformat()
                }
                
                if not healthy:
                    overall_healthy = False
                    
            except Exception as e:
                results[name] = {
                    'healthy': False,
                    'error': str(e),
                    'timestamp': datetime.now().isoformat()
                }
                overall_healthy = False
        
        return {
            'healthy': overall_healthy,
            'checks': results,
            'timestamp': datetime.now().isoformat()
        }
