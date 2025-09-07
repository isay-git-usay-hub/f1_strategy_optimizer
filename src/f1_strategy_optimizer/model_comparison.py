"""
Model Comparison and Reporting Module

This module provides functionality to compare trained models based on their
performance metrics embedded in filenames and generate comprehensive reports.
"""

import os
import re
import json
import csv
from pathlib import Path
from typing import Dict, List, Tuple, Any
import logging
from collections import defaultdict

# Use relative imports to avoid circular dependencies
from .utils.logger import setup_logger

logger = setup_logger(__name__)


class ModelComparator:
    """Class for comparing trained models and generating performance reports."""

    def __init__(self, models_dir: Path):
        """
        Initialize the ModelComparator.

        Args:
            models_dir: Path to the models directory
        """
        self.models_dir = models_dir

    def extract_metrics_from_filename(self, filename: str) -> Dict[str, float]:
        """
        Extract performance metrics from filename.

        Args:
            filename: Model filename

        Returns:
            Dictionary of extracted metrics
        """
        metrics = {}
        
        # Extract accuracy
        acc_match = re.search(r'acc_(\d+\.\d+)', filename)
        if acc_match:
            metrics['accuracy'] = float(acc_match.group(1))
            
        # Extract F1-score
        f1_match = re.search(r'f1_(\d+\.\d+)', filename)
        if f1_match:
            metrics['f1_score'] = float(f1_match.group(1))
            
        return metrics

    def scan_models(self) -> Dict[str, List[Dict[str, Any]]]:
        """
        Scan all model files and extract information.

        Returns:
            Dictionary mapping circuit names to lists of model information
        """
        circuit_models = defaultdict(list)
        
        # Walk through all subdirectories
        for root, dirs, files in os.walk(self.models_dir):
            for file in files:
                if file.startswith("model_") and file.endswith(".zip"):
                    file_path = Path(root) / file
                    circuit_name = file_path.parent.name
                    
                    # Extract metrics from filename
                    metrics = self.extract_metrics_from_filename(file)
                    
                    model_info = {
                        'filename': file,
                        'path': str(file_path),
                        'circuit': circuit_name,
                        'metrics': metrics,
                        'accuracy': metrics.get('accuracy', 0),
                        'f1_score': metrics.get('f1_score', 0)
                    }
                    
                    circuit_models[circuit_name].append(model_info)
                    
        return dict(circuit_models)

    def find_best_models(self, circuit_models: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
        """
        Find the best model for each circuit based on F1-score.

        Args:
            circuit_models: Dictionary of circuit models

        Returns:
            Dictionary mapping circuit names to their best model information
        """
        best_models = {}
        
        for circuit, models in circuit_models.items():
            if not models:
                continue
                
            # Find model with highest F1-score
            best_model = max(models, key=lambda x: x['f1_score'])
            best_models[circuit] = best_model
            
        return best_models

    def generate_csv_report(self, best_models: Dict[str, Dict[str, Any]], output_path: str) -> None:
        """
        Generate a CSV report of best models.

        Args:
            best_models: Dictionary of best models per circuit
            output_path: Path to save the CSV report
        """
        with open(output_path, 'w', newline='') as csvfile:
            fieldnames = ['circuit', 'filename', 'path', 'accuracy', 'f1_score']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            writer.writeheader()
            for circuit, model in best_models.items():
                writer.writerow({
                    'circuit': circuit,
                    'filename': model['filename'],
                    'path': model['path'],
                    'accuracy': f"{model['accuracy']:.2f}",
                    'f1_score': f"{model['f1_score']:.2f}"
                })
                
        logger.info(f"CSV report generated at: {output_path}")

    def generate_json_report(self, best_models: Dict[str, Dict[str, Any]], output_path: str) -> None:
        """
        Generate a JSON report of best models.

        Args:
            best_models: Dictionary of best models per circuit
            output_path: Path to save the JSON report
        """
        # Convert to JSON-serializable format
        report_data = {}
        for circuit, model in best_models.items():
            report_data[circuit] = {
                'filename': model['filename'],
                'path': model['path'],
                'metrics': {
                    'accuracy': round(model['accuracy'], 2),
                    'f1_score': round(model['f1_score'], 2)
                }
            }
            
        with open(output_path, 'w') as jsonfile:
            json.dump(report_data, jsonfile, indent=2)
            
        logger.info(f"JSON report generated at: {output_path}")

    def generate_markdown_report(self, best_models: Dict[str, Dict[str, Any]], output_path: str) -> None:
        """
        Generate a Markdown report of best models.

        Args:
            best_models: Dictionary of best models per circuit
            output_path: Path to save the Markdown report
        """
        with open(output_path, 'w') as mdfile:
            mdfile.write("# F1 Strategy Optimizer - Best Models Report\n\n")
            mdfile.write("## Best Performing Models by Circuit\n\n")
            
            for circuit, model in best_models.items():
                mdfile.write(f"### {circuit.upper()}\n")
                mdfile.write(f"- **Model File**: `{model['filename']}`\n")
                mdfile.write(f"- **File Path**: `{model['path']}`\n")
                mdfile.write(f"- **Accuracy**: {model['accuracy']:.2f}%\n")
                mdfile.write(f"- **F1-Score**: {model['f1_score']:.2f}\n\n")
                
        logger.info(f"Markdown report generated at: {output_path}")

    def generate_summary(self, best_models: Dict[str, Dict[str, Any]]) -> None:
        """
        Generate and print a summary of best models.

        Args:
            best_models: Dictionary of best models per circuit
        """
        print("\n" + "="*60)
        print("BEST MODELS SUMMARY")
        print("="*60)
        
        if not best_models:
            print("No models found for comparison.")
            return
            
        for circuit, model in best_models.items():
            print(f"\n{circuit.upper()}:")
            print(f"  Model: {model['filename']}")
            print(f"  Accuracy: {model['accuracy']:.2f}%")
            print(f"  F1-Score: {model['f1_score']:.2f}")
            print(f"  Path: {model['path']}")
            
        print("\n" + "="*60)

    def compare_and_report(self, output_dir: str = None) -> Dict[str, Dict[str, Any]]:
        """
        Scan models, compare performance, and generate reports.

        Args:
            output_dir: Directory to save reports (uses models_dir if None)

        Returns:
            Dictionary of best models per circuit
        """
        if output_dir is None:
            output_dir = self.models_dir
            
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Scan all models
        logger.info("Scanning models directory for trained models...")
        circuit_models = self.scan_models()
        
        if not circuit_models:
            logger.warning("No models found for comparison.")
            return {}
            
        # Find best models
        logger.info("Finding best models for each circuit...")
        best_models = self.find_best_models(circuit_models)
        
        # Generate reports
        logger.info("Generating performance reports...")
        self.generate_csv_report(best_models, str(output_path / "best_models_report.csv"))
        self.generate_json_report(best_models, str(output_path / "best_models_report.json"))
        self.generate_markdown_report(best_models, str(output_path / "best_models_report.md"))
        
        # Generate summary
        self.generate_summary(best_models)
        
        return best_models


def main():
    """Main function for model comparison and reporting."""
    from src.f1_strategy_optimizer.config import config
    
    # Initialize comparator
    comparator = ModelComparator(config.models_dir)
    
    # Compare models and generate reports
    best_models = comparator.compare_and_report()
    
    return best_models


if __name__ == "__main__":
    main()