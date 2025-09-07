"""Setup configuration for F1 Strategy Optimizer."""

from setuptools import setup, find_packages
import os

# Read README for long description
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Read requirements
with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="f1-strategy-optimizer",
    version="1.0.0",
    author="F1 Strategy Optimizer Team",
    author_email="contact@f1optimizer.ai",
    description="Reinforcement Learning for Formula 1 Race Strategy Optimization",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-org/f1-strategy-optimizer",
    project_urls={
        "Bug Tracker": "https://github.com/your-org/f1-strategy-optimizer/issues",
        "Documentation": "https://docs.f1optimizer.ai",
        "Source Code": "https://github.com/your-org/f1-strategy-optimizer",
    },
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
    python_requires=">=3.10",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-asyncio>=0.21.0", 
            "pytest-cov>=4.1.0",
            "black>=23.9.0",
            "isort>=5.12.0",
            "flake8>=6.0.0",
            "mypy>=1.6.0",
            "pre-commit>=3.4.0",
        ],
        "api": [
            "fastapi>=0.104.0",
            "uvicorn[standard]>=0.24.0",
            "gunicorn>=21.0.0",
        ],
        "monitoring": [
            "prometheus-client>=0.18.0",
            "sentry-sdk>=1.38.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "f1-optimizer=f1_strategy_optimizer.main:main",
            "f1-api=api.main:main",
        ],
    },
    include_package_data=True,
    package_data={
        "f1_strategy_optimizer": ["config/*.yaml", "data/*.json"],
    },
)
