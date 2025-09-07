"""
Strategy Extraction Module for F1 Strategy Optimizer

This module analyzes trained models and simulation results to extract
and present clear, actionable race strategies.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
from pathlib import Path
import pickle
import json
from dataclasses import dataclass
from collections import Counter

@dataclass
class RaceStrategy:
    """Data class representing a complete race strategy."""
    
    # Pit stop strategy
    pit_windows: List[Tuple[int, int]]  # [(lap_start, lap_end), ...]
    optimal_pit_laps: List[int]  # Exact recommended pit laps
    num_stops: int
    
    # Tire strategy
    tire_sequence: List[str]  # ['soft', 'medium', 'hard']
    tire_stint_lengths: List[int]  # Laps on each compound
    
    # Pace management
    pace_profile: Dict[str, List[int]]  # {'push': [1-10], 'conserve': [11-20], ...}
    fuel_management: str  # 'aggressive', 'balanced', 'conservative'
    
    # Performance metrics
    expected_position: float
    win_probability: float
    podium_probability: float
    points_probability: float
    
    # Risk assessment
    risk_level: str  # 'low', 'medium', 'high'
    weather_adaptability: str  # 'flexible', 'rigid'
    
    # Comparison with alternatives
    vs_one_stop: float  # Performance delta vs 1-stop
    vs_two_stop: float  # Performance delta vs 2-stop
    vs_three_stop: float  # Performance delta vs 3-stop


class StrategyExtractor:
    """Extract and analyze optimal strategies from trained models."""
    
    def __init__(self, config):
        """Initialize the strategy extractor."""
        self.config = config
        self.strategies_cache = {}
        
    def extract_strategy_from_model(self, model_path: str, circuit: str, 
                                   num_simulations: int = 100) -> RaceStrategy:
        """
        Extract optimal strategy by running simulations with the trained model.
        
        Args:
            model_path: Path to the trained model
            circuit: Circuit name
            num_simulations: Number of simulations to run for strategy extraction
            
        Returns:
            RaceStrategy object with extracted strategy details
        """
        from stable_baselines3 import PPO, A2C
        from .f1_env import F1StrategyEnv
        
        # Load the model
        try:
            model = PPO.load(model_path)
        except:
            try:
                model = A2C.load(model_path)
            except:
                raise ValueError(f"Could not load model from {model_path}")
        
        # Create environment
        env = F1StrategyEnv(circuit=circuit)
        
        # Run simulations to extract patterns
        pit_stops_data = []
        tire_sequences = []
        pace_decisions = []
        positions = []
        
        for _ in range(num_simulations):
            obs, _ = env.reset()
            done = False
            
            episode_pit_laps = []
            episode_tires = []
            episode_pace = []
            
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                # Record strategy decisions
                if info.get('pit_stop_made'):
                    episode_pit_laps.append(info['current_lap'])
                    episode_tires.append(info['new_tire'])
                episode_pace.append(info.get('pace_mode', 5))
            
            pit_stops_data.append(episode_pit_laps)
            tire_sequences.append(episode_tires)
            pace_decisions.append(episode_pace)
            positions.append(info.get('position', 10))
        
        # Analyze patterns to extract dominant strategy
        strategy = self._analyze_patterns(
            pit_stops_data, tire_sequences, pace_decisions, positions, circuit
        )
        
        return strategy
    
    def _analyze_patterns(self, pit_stops_data: List[List[int]], 
                         tire_sequences: List[List[str]],
                         pace_decisions: List[List[int]], 
                         positions: List[int],
                         circuit: str) -> RaceStrategy:
        """Analyze simulation patterns to extract the dominant strategy."""
        
        # Analyze pit stop patterns
        all_pit_laps = [lap for episode in pit_stops_data for lap in episode]
        if all_pit_laps:
            # Find common pit windows
            pit_windows = self._find_pit_windows(all_pit_laps)
            optimal_pit_laps = self._find_optimal_pit_laps(all_pit_laps)
            num_stops = int(np.median([len(stops) for stops in pit_stops_data]))
        else:
            pit_windows = []
            optimal_pit_laps = []
            num_stops = 0
        
        # Analyze tire strategy
        tire_sequence, tire_stint_lengths = self._analyze_tire_strategy(
            tire_sequences, circuit
        )
        
        # Analyze pace management
        pace_profile = self._analyze_pace_profile(pace_decisions)
        fuel_management = self._determine_fuel_strategy(pace_decisions)
        
        # Calculate performance metrics
        expected_position = np.mean(positions)
        win_probability = sum(1 for p in positions if p == 1) / len(positions)
        podium_probability = sum(1 for p in positions if p <= 3) / len(positions)
        points_probability = sum(1 for p in positions if p <= 10) / len(positions)
        
        # Assess risk level
        risk_level = self._assess_risk_level(num_stops, tire_sequence)
        weather_adaptability = self._assess_weather_adaptability(tire_sequence)
        
        # Compare with alternative strategies
        vs_one_stop = self._compare_with_strategy(1, expected_position)
        vs_two_stop = self._compare_with_strategy(2, expected_position)
        vs_three_stop = self._compare_with_strategy(3, expected_position)
        
        return RaceStrategy(
            pit_windows=pit_windows,
            optimal_pit_laps=optimal_pit_laps,
            num_stops=num_stops,
            tire_sequence=tire_sequence,
            tire_stint_lengths=tire_stint_lengths,
            pace_profile=pace_profile,
            fuel_management=fuel_management,
            expected_position=expected_position,
            win_probability=win_probability,
            podium_probability=podium_probability,
            points_probability=points_probability,
            risk_level=risk_level,
            weather_adaptability=weather_adaptability,
            vs_one_stop=vs_one_stop,
            vs_two_stop=vs_two_stop,
            vs_three_stop=vs_three_stop
        )
    
    def _find_pit_windows(self, pit_laps: List[int]) -> List[Tuple[int, int]]:
        """Find optimal pit stop windows from pit lap data."""
        if not pit_laps:
            return []
        
        # Cluster pit laps to find windows
        pit_laps_sorted = sorted(pit_laps)
        windows = []
        
        current_window_start = pit_laps_sorted[0]
        current_window_end = pit_laps_sorted[0]
        
        for lap in pit_laps_sorted[1:]:
            if lap - current_window_end <= 5:  # Within 5 laps
                current_window_end = lap
            else:
                windows.append((current_window_start - 2, current_window_end + 2))
                current_window_start = lap
                current_window_end = lap
        
        windows.append((current_window_start - 2, current_window_end + 2))
        return windows
    
    def _find_optimal_pit_laps(self, pit_laps: List[int]) -> List[int]:
        """Find the most common pit stop laps."""
        if not pit_laps:
            return []
        
        lap_counts = Counter(pit_laps)
        # Group nearby laps
        grouped_laps = {}
        for lap, count in lap_counts.items():
            group_found = False
            for group_lap in grouped_laps:
                if abs(lap - group_lap) <= 3:
                    grouped_laps[group_lap] += count
                    group_found = True
                    break
            if not group_found:
                grouped_laps[lap] = count
        
        # Return top pit laps
        sorted_laps = sorted(grouped_laps.items(), key=lambda x: x[1], reverse=True)
        return [lap for lap, _ in sorted_laps[:3]]
    
    def _analyze_tire_strategy(self, tire_sequences: List[List[str]], 
                              circuit: str) -> Tuple[List[str], List[int]]:
        """Analyze tire sequences to find optimal strategy."""
        if not tire_sequences or not any(tire_sequences):
            # Default strategy based on circuit
            if circuit in ['monaco', 'hungary']:
                return ['soft', 'hard'], [25, 53]
            else:
                return ['medium', 'hard'], [20, 32]
        
        # Find most common tire sequence
        sequence_strings = ['-'.join(seq) for seq in tire_sequences if seq]
        if sequence_strings:
            most_common = Counter(sequence_strings).most_common(1)[0][0]
            tire_sequence = most_common.split('-')
        else:
            tire_sequence = ['medium', 'hard']
        
        # Calculate stint lengths
        total_laps = self.config.circuits[circuit]['laps']
        num_stints = len(tire_sequence)
        base_stint = total_laps // num_stints
        tire_stint_lengths = [base_stint] * (num_stints - 1)
        tire_stint_lengths.append(total_laps - sum(tire_stint_lengths))
        
        return tire_sequence, tire_stint_lengths
    
    def _analyze_pace_profile(self, pace_decisions: List[List[int]]) -> Dict[str, List[int]]:
        """Analyze pace decisions to create pace profile."""
        if not pace_decisions or not any(pace_decisions):
            return {
                'push': list(range(1, 11)),
                'balanced': list(range(11, 41)),
                'conserve': list(range(41, 51))
            }
        
        # Flatten pace decisions and analyze patterns
        all_paces = []
        for episode_paces in pace_decisions:
            for lap, pace in enumerate(episode_paces, 1):
                all_paces.append((lap, pace))
        
        # Group laps by pace intensity
        push_laps = [lap for lap, pace in all_paces if pace >= 8]
        balanced_laps = [lap for lap, pace in all_paces if 4 <= pace < 8]
        conserve_laps = [lap for lap, pace in all_paces if pace < 4]
        
        return {
            'push': sorted(set(push_laps[:20])),  # Limit to avoid huge lists
            'balanced': sorted(set(balanced_laps[:30])),
            'conserve': sorted(set(conserve_laps[:20]))
        }
    
    def _determine_fuel_strategy(self, pace_decisions: List[List[int]]) -> str:
        """Determine overall fuel management strategy."""
        if not pace_decisions or not any(pace_decisions):
            return 'balanced'
        
        avg_pace = np.mean([pace for episode in pace_decisions for pace in episode])
        
        if avg_pace >= 7:
            return 'aggressive'
        elif avg_pace >= 4:
            return 'balanced'
        else:
            return 'conservative'
    
    def _assess_risk_level(self, num_stops: int, tire_sequence: List[str]) -> str:
        """Assess the risk level of the strategy."""
        risk_score = 0
        
        # More stops = higher risk
        if num_stops >= 3:
            risk_score += 2
        elif num_stops == 2:
            risk_score += 1
        
        # Soft tires = higher risk
        if 'soft' in tire_sequence:
            risk_score += 1
        
        if risk_score >= 3:
            return 'high'
        elif risk_score >= 1:
            return 'medium'
        else:
            return 'low'
    
    def _assess_weather_adaptability(self, tire_sequence: List[str]) -> str:
        """Assess how adaptable the strategy is to weather changes."""
        # Strategies with medium compounds are more flexible
        if 'medium' in tire_sequence:
            return 'flexible'
        else:
            return 'rigid'
    
    def _compare_with_strategy(self, num_stops: int, current_position: float) -> float:
        """Compare current strategy performance with alternative stop strategies."""
        # Baseline positions for different strategies (hypothetical)
        baseline_positions = {
            1: 8.5,  # One-stop typically P8-9
            2: 6.5,  # Two-stop typically P6-7
            3: 7.5   # Three-stop typically P7-8
        }
        
        baseline = baseline_positions.get(num_stops, 10.0)
        return baseline - current_position  # Positive means current is better
    
    def generate_strategy_report(self, strategy: RaceStrategy, circuit: str) -> str:
        """Generate a human-readable strategy report."""
        
        report = f"""
# 🏁 OPTIMAL RACE STRATEGY - {circuit.upper()}
        
## 📊 STRATEGY OVERVIEW
- **Strategy Type**: {strategy.num_stops}-stop strategy
- **Risk Level**: {strategy.risk_level.upper()}
- **Expected Position**: P{strategy.expected_position:.1f}
- **Win Probability**: {strategy.win_probability:.1%}
- **Podium Probability**: {strategy.podium_probability:.1%}

## 🛞 TIRE STRATEGY
**Recommended Sequence**: {' → '.join([t.upper() for t in strategy.tire_sequence])}
**Stint Lengths**: {' / '.join([f"{s} laps" for s in strategy.tire_stint_lengths])}

## 🏎️ PIT STOP WINDOWS
"""
        for i, (start, end) in enumerate(strategy.pit_windows, 1):
            report += f"**Stop {i}**: Lap {start} - {end}"
            if i <= len(strategy.optimal_pit_laps):
                report += f" (Optimal: Lap {strategy.optimal_pit_laps[i-1]})\n"
            else:
                report += "\n"
        
        report += f"""
## ⚡ PACE MANAGEMENT
- **Fuel Strategy**: {strategy.fuel_management.upper()}
- **Push Laps**: {', '.join(map(str, strategy.pace_profile.get('push', [])[:10]))}...
- **Conservation Laps**: {', '.join(map(str, strategy.pace_profile.get('conserve', [])[:10]))}...

## 📈 PERFORMANCE COMPARISON
- vs 1-Stop: {'+' if strategy.vs_one_stop > 0 else ''}{strategy.vs_one_stop:.1f} positions
- vs 2-Stop: {'+' if strategy.vs_two_stop > 0 else ''}{strategy.vs_two_stop:.1f} positions  
- vs 3-Stop: {'+' if strategy.vs_three_stop > 0 else ''}{strategy.vs_three_stop:.1f} positions

## 💡 KEY RECOMMENDATIONS
"""
        
        # Add specific recommendations
        if strategy.num_stops == 1:
            report += "1. **Tire Management Critical**: Single stop requires excellent tire preservation\n"
            report += "2. **Track Position Priority**: Avoid getting stuck in traffic\n"
        elif strategy.num_stops == 2:
            report += "1. **Balanced Approach**: Good compromise between speed and tire life\n"
            report += "2. **Undercut Opportunity**: Use first stop to gain track position\n"
        else:
            report += "1. **Fresh Tire Advantage**: Maximize pace on newer tires\n"
            report += "2. **Traffic Management**: Multiple stops risk losing positions\n"
        
        if strategy.risk_level == 'high':
            report += "3. **High Risk Strategy**: Requires perfect execution\n"
        
        if strategy.weather_adaptability == 'flexible':
            report += "4. **Weather Flexible**: Can adapt if conditions change\n"
        
        report += f"""
## 🎯 SUCCESS FACTORS
- Points Finish Probability: {strategy.points_probability:.1%}
- Weather Adaptability: {strategy.weather_adaptability.upper()}
- Execution Difficulty: {strategy.risk_level.upper()}

---
*Strategy extracted from AI model trained on {circuit} circuit data*
"""
        
        return report
    
    def save_strategy(self, strategy: RaceStrategy, circuit: str, filepath: str):
        """Save strategy to file for future reference."""
        strategy_dict = {
            'circuit': circuit,
            'pit_windows': strategy.pit_windows,
            'optimal_pit_laps': strategy.optimal_pit_laps,
            'num_stops': strategy.num_stops,
            'tire_sequence': strategy.tire_sequence,
            'tire_stint_lengths': strategy.tire_stint_lengths,
            'pace_profile': strategy.pace_profile,
            'fuel_management': strategy.fuel_management,
            'expected_position': strategy.expected_position,
            'win_probability': strategy.win_probability,
            'podium_probability': strategy.podium_probability,
            'points_probability': strategy.points_probability,
            'risk_level': strategy.risk_level,
            'weather_adaptability': strategy.weather_adaptability,
            'vs_one_stop': strategy.vs_one_stop,
            'vs_two_stop': strategy.vs_two_stop,
            'vs_three_stop': strategy.vs_three_stop
        }
        
        with open(filepath, 'w') as f:
            json.dump(strategy_dict, f, indent=2)
    
    def load_strategy(self, filepath: str) -> Tuple[RaceStrategy, str]:
        """Load a saved strategy from file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        strategy = RaceStrategy(
            pit_windows=data['pit_windows'],
            optimal_pit_laps=data['optimal_pit_laps'],
            num_stops=data['num_stops'],
            tire_sequence=data['tire_sequence'],
            tire_stint_lengths=data['tire_stint_lengths'],
            pace_profile=data['pace_profile'],
            fuel_management=data['fuel_management'],
            expected_position=data['expected_position'],
            win_probability=data['win_probability'],
            podium_probability=data['podium_probability'],
            points_probability=data['points_probability'],
            risk_level=data['risk_level'],
            weather_adaptability=data['weather_adaptability'],
            vs_one_stop=data['vs_one_stop'],
            vs_two_stop=data['vs_two_stop'],
            vs_three_stop=data['vs_three_stop']
        )
        
        return strategy, data['circuit']
