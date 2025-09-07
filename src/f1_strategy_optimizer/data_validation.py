"""
Data Validation and Quality Management Pipeline.

This module provides comprehensive data validation, versioning, and quality checks
using Great Expectations and custom validation rules for F1 telemetry data.
"""

import logging
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import pandas as pd
from pathlib import Path
import json
import hashlib
from datetime import datetime
import yaml
from dataclasses import dataclass, asdict
import pickle

from .config import config
from .utils.logger import setup_logger

logger = setup_logger(__name__)


@dataclass
class DataVersion:
    """Data version metadata."""
    version_id: str
    timestamp: str
    source: str
    checksum: str
    row_count: int
    column_count: int
    validation_status: str
    validation_report: Dict[str, Any]
    
    def to_dict(self):
        """Convert to dictionary."""
        return asdict(self)


class DataValidator:
    """Comprehensive data validation for F1 telemetry and race data."""
    
    def __init__(self, data_dir: Optional[Path] = None):
        """
        Initialize data validator.
        
        Args:
            data_dir: Directory for data storage
        """
        self.data_dir = data_dir or config.data_dir
        self.validation_rules = self._load_validation_rules()
        self.version_history = []
        
    def _load_validation_rules(self) -> Dict[str, Any]:
        """Load validation rules from configuration."""
        return {
            'telemetry': {
                'required_columns': [
                    'lap', 'time', 'speed', 'throttle', 'brake',
                    'gear', 'rpm', 'drs', 'fuel_flow'
                ],
                'value_ranges': {
                    'speed': (0, 400),  # km/h
                    'throttle': (0, 100),  # percentage
                    'brake': (0, 100),  # percentage
                    'gear': (0, 8),  # gear number
                    'rpm': (0, 15000),  # RPM
                    'fuel_flow': (0, 100)  # kg/h
                },
                'data_types': {
                    'lap': 'int',
                    'time': 'float',
                    'speed': 'float',
                    'throttle': 'float',
                    'brake': 'float',
                    'gear': 'int',
                    'rpm': 'float',
                    'drs': 'bool',
                    'fuel_flow': 'float'
                }
            },
            'race_data': {
                'required_columns': [
                    'driver', 'position', 'lap', 'lap_time', 'sector_1',
                    'sector_2', 'sector_3', 'tire_compound', 'tire_age'
                ],
                'value_ranges': {
                    'position': (1, 20),
                    'lap': (1, 100),
                    'lap_time': (60, 180),  # seconds
                    'sector_1': (15, 45),
                    'sector_2': (20, 60),
                    'sector_3': (15, 45),
                    'tire_age': (0, 50)
                },
                'data_types': {
                    'driver': 'str',
                    'position': 'int',
                    'lap': 'int',
                    'lap_time': 'float',
                    'sector_1': 'float',
                    'sector_2': 'float',
                    'sector_3': 'float',
                    'tire_compound': 'str',
                    'tire_age': 'int'
                }
            },
            'weather_data': {
                'required_columns': [
                    'timestamp', 'air_temp', 'track_temp', 'humidity',
                    'pressure', 'wind_speed', 'wind_direction', 'rain'
                ],
                'value_ranges': {
                    'air_temp': (-10, 50),  # celsius
                    'track_temp': (-10, 70),  # celsius
                    'humidity': (0, 100),  # percentage
                    'pressure': (900, 1100),  # mbar
                    'wind_speed': (0, 100),  # km/h
                    'wind_direction': (0, 360)  # degrees
                },
                'data_types': {
                    'timestamp': 'datetime',
                    'air_temp': 'float',
                    'track_temp': 'float',
                    'humidity': 'float',
                    'pressure': 'float',
                    'wind_speed': 'float',
                    'wind_direction': 'float',
                    'rain': 'bool'
                }
            }
        }
    
    def validate_dataframe(self, df: pd.DataFrame, data_type: str) -> Tuple[bool, Dict[str, Any]]:
        """
        Validate a pandas DataFrame against rules.
        
        Args:
            df: DataFrame to validate
            data_type: Type of data ('telemetry', 'race_data', or 'weather_data')
            
        Returns:
            Tuple of (is_valid, validation_report)
        """
        if data_type not in self.validation_rules:
            raise ValueError(f"Unknown data type: {data_type}")
        
        rules = self.validation_rules[data_type]
        report = {
            'data_type': data_type,
            'timestamp': datetime.now().isoformat(),
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'validation_checks': [],
            'errors': [],
            'warnings': [],
            'statistics': {}
        }
        
        is_valid = True
        
        # Check required columns
        missing_columns = set(rules['required_columns']) - set(df.columns)
        if missing_columns:
            is_valid = False
            report['errors'].append(f"Missing required columns: {missing_columns}")
        else:
            report['validation_checks'].append({
                'check': 'required_columns',
                'status': 'passed'
            })
        
        # Check data types
        for col, expected_type in rules['data_types'].items():
            if col in df.columns:
                actual_type = str(df[col].dtype)
                type_match = self._check_type_compatibility(actual_type, expected_type)
                
                if not type_match:
                    report['warnings'].append(
                        f"Column '{col}' has type '{actual_type}', expected '{expected_type}'"
                    )
                else:
                    report['validation_checks'].append({
                        'check': f'data_type_{col}',
                        'status': 'passed'
                    })
        
        # Check value ranges
        for col, (min_val, max_val) in rules['value_ranges'].items():
            if col in df.columns:
                out_of_range = df[(df[col] < min_val) | (df[col] > max_val)]
                if len(out_of_range) > 0:
                    pct_invalid = (len(out_of_range) / len(df)) * 100
                    
                    if pct_invalid > 5:  # More than 5% invalid is an error
                        is_valid = False
                        report['errors'].append(
                            f"Column '{col}' has {len(out_of_range)} ({pct_invalid:.2f}%) values out of range [{min_val}, {max_val}]"
                        )
                    else:
                        report['warnings'].append(
                            f"Column '{col}' has {len(out_of_range)} ({pct_invalid:.2f}%) values out of range [{min_val}, {max_val}]"
                        )
                else:
                    report['validation_checks'].append({
                        'check': f'value_range_{col}',
                        'status': 'passed'
                    })
        
        # Check for null values
        null_counts = df.isnull().sum()
        for col, null_count in null_counts.items():
            if null_count > 0:
                pct_null = (null_count / len(df)) * 100
                if col in rules['required_columns'] and pct_null > 1:
                    is_valid = False
                    report['errors'].append(
                        f"Required column '{col}' has {null_count} ({pct_null:.2f}%) null values"
                    )
                elif pct_null > 10:
                    report['warnings'].append(
                        f"Column '{col}' has {null_count} ({pct_null:.2f}%) null values"
                    )
        
        # Calculate statistics
        report['statistics'] = {
            'column_stats': {}
        }
        
        for col in df.columns:
            if df[col].dtype in ['float64', 'int64']:
                report['statistics']['column_stats'][col] = {
                    'mean': float(df[col].mean()),
                    'std': float(df[col].std()),
                    'min': float(df[col].min()),
                    'max': float(df[col].max()),
                    'median': float(df[col].median()),
                    'null_count': int(df[col].isnull().sum())
                }
        
        report['is_valid'] = is_valid
        return is_valid, report
    
    def _check_type_compatibility(self, actual: str, expected: str) -> bool:
        """Check if actual data type is compatible with expected."""
        type_mapping = {
            'int': ['int64', 'int32', 'int16', 'int8'],
            'float': ['float64', 'float32', 'float16'],
            'str': ['object', 'string'],
            'bool': ['bool'],
            'datetime': ['datetime64[ns]', 'datetime64']
        }
        
        expected_types = type_mapping.get(expected, [expected])
        return any(t in actual for t in expected_types)
    
    def version_data(self, df: pd.DataFrame, source: str, 
                     metadata: Optional[Dict] = None) -> DataVersion:
        """
        Create a versioned snapshot of data.
        
        Args:
            df: DataFrame to version
            source: Data source identifier
            metadata: Additional metadata
            
        Returns:
            DataVersion object
        """
        # Calculate checksum
        data_bytes = pickle.dumps(df)
        checksum = hashlib.sha256(data_bytes).hexdigest()
        
        # Generate version ID
        timestamp = datetime.now()
        version_id = f"{source}_{timestamp.strftime('%Y%m%d_%H%M%S')}_{checksum[:8]}"
        
        # Validate data
        data_type = self._infer_data_type(df)
        is_valid, validation_report = self.validate_dataframe(df, data_type)
        
        # Create version object
        version = DataVersion(
            version_id=version_id,
            timestamp=timestamp.isoformat(),
            source=source,
            checksum=checksum,
            row_count=len(df),
            column_count=len(df.columns),
            validation_status='valid' if is_valid else 'invalid',
            validation_report=validation_report
        )
        
        # Save versioned data
        version_dir = self.data_dir / 'versions' / version_id
        version_dir.mkdir(parents=True, exist_ok=True)
        
        # Save data
        df.to_parquet(version_dir / 'data.parquet')
        
        # Save metadata
        with open(version_dir / 'metadata.json', 'w') as f:
            json.dump(version.to_dict(), f, indent=2)
        
        # Update version history
        self.version_history.append(version)
        self._save_version_history()
        
        logger.info(f"Created data version: {version_id}")
        return version
    
    def _infer_data_type(self, df: pd.DataFrame) -> str:
        """Infer the type of data from DataFrame columns."""
        columns = set(df.columns)
        
        for data_type, rules in self.validation_rules.items():
            required = set(rules['required_columns'])
            if required.issubset(columns):
                return data_type
        
        # Default to telemetry if can't determine
        return 'telemetry'
    
    def _save_version_history(self):
        """Save version history to file."""
        history_file = self.data_dir / 'version_history.json'
        history_data = [v.to_dict() for v in self.version_history]
        
        with open(history_file, 'w') as f:
            json.dump(history_data, f, indent=2)
    
    def load_version(self, version_id: str) -> pd.DataFrame:
        """
        Load a specific version of data.
        
        Args:
            version_id: Version identifier
            
        Returns:
            DataFrame with versioned data
        """
        version_dir = self.data_dir / 'versions' / version_id
        
        if not version_dir.exists():
            raise ValueError(f"Version not found: {version_id}")
        
        # Load data
        df = pd.read_parquet(version_dir / 'data.parquet')
        
        # Verify checksum
        data_bytes = pickle.dumps(df)
        checksum = hashlib.sha256(data_bytes).hexdigest()
        
        with open(version_dir / 'metadata.json', 'r') as f:
            metadata = json.load(f)
        
        if metadata['checksum'] != checksum:
            logger.warning(f"Checksum mismatch for version {version_id}")
        
        return df
    
    def get_version_history(self) -> List[DataVersion]:
        """Get version history."""
        history_file = self.data_dir / 'version_history.json'
        
        if history_file.exists():
            with open(history_file, 'r') as f:
                history_data = json.load(f)
            
            self.version_history = [
                DataVersion(**v) for v in history_data
            ]
        
        return self.version_history
    
    def compare_versions(self, version_id_1: str, version_id_2: str) -> Dict[str, Any]:
        """
        Compare two data versions.
        
        Args:
            version_id_1: First version ID
            version_id_2: Second version ID
            
        Returns:
            Comparison report
        """
        df1 = self.load_version(version_id_1)
        df2 = self.load_version(version_id_2)
        
        comparison = {
            'version_1': version_id_1,
            'version_2': version_id_2,
            'row_difference': len(df2) - len(df1),
            'column_difference': len(df2.columns) - len(df1.columns),
            'new_columns': list(set(df2.columns) - set(df1.columns)),
            'removed_columns': list(set(df1.columns) - set(df2.columns)),
            'common_columns': list(set(df1.columns) & set(df2.columns))
        }
        
        # Compare statistics for common columns
        comparison['statistical_changes'] = {}
        for col in comparison['common_columns']:
            if df1[col].dtype in ['float64', 'int64'] and df2[col].dtype in ['float64', 'int64']:
                comparison['statistical_changes'][col] = {
                    'mean_change': float(df2[col].mean() - df1[col].mean()),
                    'std_change': float(df2[col].std() - df1[col].std()),
                    'min_change': float(df2[col].min() - df1[col].min()),
                    'max_change': float(df2[col].max() - df1[col].max())
                }
        
        return comparison


class DataAugmentation:
    """Data augmentation techniques for F1 telemetry data."""
    
    @staticmethod
    def add_noise(df: pd.DataFrame, columns: List[str], 
                  noise_level: float = 0.05) -> pd.DataFrame:
        """
        Add Gaussian noise to specified columns.
        
        Args:
            df: Input DataFrame
            columns: Columns to add noise to
            noise_level: Standard deviation of noise as fraction of column std
            
        Returns:
            Augmented DataFrame
        """
        df_aug = df.copy()
        
        for col in columns:
            if col in df.columns and df[col].dtype in ['float64', 'int64']:
                std = df[col].std()
                noise = np.random.normal(0, std * noise_level, len(df))
                df_aug[col] = df[col] + noise
        
        return df_aug
    
    @staticmethod
    def time_shift(df: pd.DataFrame, shift_range: Tuple[float, float] = (-0.1, 0.1)) -> pd.DataFrame:
        """
        Apply random time shifts to lap times.
        
        Args:
            df: Input DataFrame
            shift_range: Range of time shift in seconds
            
        Returns:
            Augmented DataFrame
        """
        df_aug = df.copy()
        
        if 'lap_time' in df.columns:
            shift = np.random.uniform(shift_range[0], shift_range[1], len(df))
            df_aug['lap_time'] = df['lap_time'] + shift
        
        return df_aug
    
    @staticmethod
    def interpolate_missing(df: pd.DataFrame, method: str = 'linear') -> pd.DataFrame:
        """
        Interpolate missing values.
        
        Args:
            df: Input DataFrame
            method: Interpolation method
            
        Returns:
            DataFrame with interpolated values
        """
        df_aug = df.copy()
        
        for col in df.columns:
            if df[col].dtype in ['float64', 'int64']:
                df_aug[col] = df[col].interpolate(method=method)
        
        return df_aug
    
    @staticmethod
    def synthetic_weather_variations(df: pd.DataFrame, n_variations: int = 5) -> List[pd.DataFrame]:
        """
        Generate synthetic weather variations.
        
        Args:
            df: Input DataFrame with weather data
            n_variations: Number of variations to generate
            
        Returns:
            List of DataFrames with weather variations
        """
        variations = []
        
        for i in range(n_variations):
            df_var = df.copy()
            
            if 'air_temp' in df.columns:
                # Add temperature variation
                temp_change = np.random.uniform(-5, 5)
                df_var['air_temp'] = df['air_temp'] + temp_change
                
                # Track temperature follows air temperature with some lag
                if 'track_temp' in df.columns:
                    df_var['track_temp'] = df['track_temp'] + temp_change * 1.5
            
            if 'humidity' in df.columns:
                # Add humidity variation
                humidity_change = np.random.uniform(-20, 20)
                df_var['humidity'] = np.clip(df['humidity'] + humidity_change, 0, 100)
            
            if 'wind_speed' in df.columns:
                # Add wind variation
                wind_change = np.random.uniform(-10, 10)
                df_var['wind_speed'] = np.clip(df['wind_speed'] + wind_change, 0, 100)
            
            variations.append(df_var)
        
        return variations
    
    @staticmethod
    def generate_tire_degradation_scenarios(base_degradation: np.ndarray, 
                                           n_scenarios: int = 10) -> List[np.ndarray]:
        """
        Generate different tire degradation scenarios.
        
        Args:
            base_degradation: Base tire degradation curve
            n_scenarios: Number of scenarios to generate
            
        Returns:
            List of degradation curves
        """
        scenarios = []
        
        for i in range(n_scenarios):
            # Random parameters for degradation
            linear_factor = np.random.uniform(0.8, 1.2)
            exponential_factor = np.random.uniform(0.9, 1.1)
            cliff_point = np.random.uniform(0.7, 0.95)
            
            # Generate degradation curve
            degradation = base_degradation * linear_factor
            
            # Add exponential component
            laps = np.arange(len(degradation))
            exponential_component = np.exp(laps * 0.05 * exponential_factor) - 1
            exponential_component = exponential_component / exponential_component.max() * 0.3
            degradation = degradation + exponential_component
            
            # Add cliff effect
            cliff_idx = int(len(degradation) * cliff_point)
            degradation[cliff_idx:] *= 1.5
            
            # Clip to valid range
            degradation = np.clip(degradation, 0, 1)
            
            scenarios.append(degradation)
        
        return scenarios


class FeatureEngineering:
    """Feature engineering for F1 strategy optimization."""
    
    @staticmethod
    def create_strategy_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Create strategy-related features.
        
        Args:
            df: Input DataFrame with race data
            
        Returns:
            DataFrame with additional features
        """
        df_feat = df.copy()
        
        # Lap-based features
        if 'lap' in df.columns and 'total_laps' in df.columns:
            df_feat['race_progress'] = df['lap'] / df['total_laps']
            df_feat['laps_remaining'] = df['total_laps'] - df['lap']
        
        # Tire-based features
        if 'tire_age' in df.columns:
            df_feat['tire_freshness'] = 1 / (1 + df['tire_age'])
            df_feat['tire_critical'] = (df['tire_age'] > 20).astype(int)
        
        # Position-based features
        if 'position' in df.columns:
            df_feat['in_points'] = (df['position'] <= 10).astype(int)
            df_feat['podium_position'] = (df['position'] <= 3).astype(int)
            df_feat['position_normalized'] = (21 - df['position']) / 20
        
        # Gap-based features
        if 'gap_to_leader' in df.columns and 'gap_to_next' in df.columns:
            df_feat['gap_ratio'] = df['gap_to_next'] / (df['gap_to_leader'] + 1)
            df_feat['under_pressure'] = (df['gap_to_next'] < 1.0).astype(int)
        
        # Pace-based features
        if 'lap_time' in df.columns:
            # Rolling statistics
            df_feat['lap_time_ma5'] = df['lap_time'].rolling(5, min_periods=1).mean()
            df_feat['lap_time_std5'] = df['lap_time'].rolling(5, min_periods=1).std()
            df_feat['pace_trend'] = df['lap_time'].diff()
            df_feat['pace_consistency'] = df['lap_time_std5'] < df['lap_time_std5'].median()
        
        # Pit window features
        if 'lap' in df.columns:
            df_feat['early_window'] = ((df['lap'] >= 15) & (df['lap'] <= 25)).astype(int)
            df_feat['optimal_window'] = ((df['lap'] >= 20) & (df['lap'] <= 35)).astype(int)
            df_feat['late_window'] = ((df['lap'] >= 30) & (df['lap'] <= 45)).astype(int)
        
        # Weather impact features
        if 'rain' in df.columns and 'lap_time' in df.columns:
            dry_pace = df[df['rain'] == False]['lap_time'].mean()
            wet_pace = df[df['rain'] == True]['lap_time'].mean()
            df_feat['weather_impact'] = np.where(
                df['rain'], 
                (df['lap_time'] - dry_pace) / dry_pace,
                0
            )
        
        return df_feat
    
    @staticmethod
    def create_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Create interaction features between variables.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with interaction features
        """
        df_feat = df.copy()
        
        # Tire age × Track temperature interaction
        if 'tire_age' in df.columns and 'track_temp' in df.columns:
            df_feat['tire_temp_stress'] = df['tire_age'] * df['track_temp'] / 30
        
        # Position × Laps remaining interaction
        if 'position' in df.columns and 'laps_remaining' in df.columns:
            df_feat['recovery_potential'] = (21 - df['position']) * df['laps_remaining'] / 50
        
        # Fuel × Pace interaction
        if 'fuel_load' in df.columns and 'lap_time' in df.columns:
            df_feat['fuel_adjusted_pace'] = df['lap_time'] - (df['fuel_load'] * 0.03)
        
        return df_feat
    
    @staticmethod
    def create_temporal_features(df: pd.DataFrame, window_sizes: List[int] = [3, 5, 10]) -> pd.DataFrame:
        """
        Create temporal/sequential features.
        
        Args:
            df: Input DataFrame
            window_sizes: List of window sizes for rolling features
            
        Returns:
            DataFrame with temporal features
        """
        df_feat = df.copy()
        
        for col in ['lap_time', 'sector_1', 'sector_2', 'sector_3']:
            if col in df.columns:
                for window in window_sizes:
                    # Rolling statistics
                    df_feat[f'{col}_ma{window}'] = df[col].rolling(window, min_periods=1).mean()
                    df_feat[f'{col}_std{window}'] = df[col].rolling(window, min_periods=1).std()
                    df_feat[f'{col}_min{window}'] = df[col].rolling(window, min_periods=1).min()
                    df_feat[f'{col}_max{window}'] = df[col].rolling(window, min_periods=1).max()
                    
                    # Trend features
                    df_feat[f'{col}_trend{window}'] = (
                        df[col] - df_feat[f'{col}_ma{window}']
                    ) / df_feat[f'{col}_std{window}'].fillna(1)
        
        return df_feat
