"""
Advanced logging utilities for F1 Strategy Optimizer.
"""

import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Optional
import json
import time
from datetime import datetime

class JSONFormatter(logging.Formatter):
    """JSON formatter for structured logging."""

    def format(self, record):
        log_entry = {
            'timestamp': datetime.utcnow().isoformat(),
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno
        }

        if hasattr(record, 'extra_fields'):
            log_entry.update(record.extra_fields)

        return json.dumps(log_entry)

class PerformanceFilter(logging.Filter):
    """Filter to add performance metrics to log records."""

    def filter(self, record):
        if not hasattr(record, 'start_time'):
            record.start_time = time.time()
        return True

def setup_logger(name: str, 
                log_level: str = "INFO",
                log_file: Optional[str] = None,
                json_format: bool = False,
                max_bytes: int = 10 * 1024 * 1024,  # 10MB
                backup_count: int = 5) -> logging.Logger:
    """
    Setup enhanced logger with rotation and structured logging.

    Args:
        name: Logger name
        log_level: Logging level
        log_file: Optional log file path
        json_format: Use JSON formatting
        max_bytes: Max log file size before rotation
        backup_count: Number of backup files to keep

    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, log_level.upper()))

    # Remove existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_format = JSONFormatter() if json_format else logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    console_handler.setFormatter(console_format)
    console_handler.addFilter(PerformanceFilter())
    logger.addHandler(console_handler)

    # File handler with rotation
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.handlers.RotatingFileHandler(
            log_path, maxBytes=max_bytes, backupCount=backup_count
        )
        file_format = JSONFormatter() if json_format else logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(file_format)
        file_handler.addFilter(PerformanceFilter())
        logger.addHandler(file_handler)

    return logger

def log_performance(func):
    """Decorator to log function performance."""
    def wrapper(*args, **kwargs):
        logger = logging.getLogger(func.__module__)
        start_time = time.time()

        try:
            result = func(*args, **kwargs)
            duration = time.time() - start_time
            logger.info(f"{func.__name__} completed in {duration:.3f}s")
            return result
        except Exception as e:
            duration = time.time() - start_time
            logger.error(f"{func.__name__} failed after {duration:.3f}s: {e}")
            raise

    return wrapper

class ContextLogger:
    """Context manager for logging with additional context."""

    def __init__(self, logger: logging.Logger, context: dict):
        self.logger = logger
        self.context = context
        self.start_time = None

    def __enter__(self):
        self.start_time = time.time()
        self.logger.info("Starting operation", extra={'extra_fields': self.context})
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        duration = time.time() - self.start_time
        context = {**self.context, 'duration': duration}

        if exc_type:
            self.logger.error(f"Operation failed: {exc_val}", 
                            extra={'extra_fields': context})
        else:
            self.logger.info("Operation completed", 
                           extra={'extra_fields': context})
