#!/usr/bin/env python
"""Pareto front analysis script.

This script loads evaluation metrics from CSV files and computes
Pareto fronts and hypervolume indicators.
"""

import sys
from pathlib import Path
import argparse
import yaml
import glob
import numpy as np
import pandas as pd

# Add src to path - import directly to avoid runner.py dependency
import importlib.util
pareto_path = Path(__file__).parent.parent / "src" / "martsim" / "eval" / "pareto.py"
spec = importlib.util.spec_from_file_location("pareto", pareto_path)
pareto = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pareto)

pareto_front = pareto.pareto_front
hypervolume = pareto.hypervolume
save_front_csv = pareto.save_front_csv
plot_pareto = pareto.plot_pareto


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Analyze Pareto front from evaluation metrics'
    )
    parser.add_argument(
        '--config', type=str, required=True,
        help='Path to Pareto config YAML file'
    )
    return parser.parse_args()


def load_metrics_from_csvs(glob_pattern: str, columns: list) -> pd.DataFrame:
    """Load and combine metrics from multiple CSV files.
    
    Args:
        glob_pattern: Glob pattern for CSV files
        columns: List of column names to extract
        
    Returns:
        Combined DataFrame
    """
    csv_files = glob.glob(glob_pattern)
    
    if not csv_files:
        raise ValueError(f"No CSV files found matching pattern: {glob_pattern}")
    
    all_data = []
    
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            
            # Check if required columns exist
            missing_cols = set(columns) - set(df.columns)
            if missing_cols:
                print(f"Warning: {csv_file} missing columns: {missing_cols}")
                continue
            
            # Extract relevant columns
            subset = df[columns].copy()
            subset['_source_file'] = Path(csv_file).name
            all_data.append(subset)
            
        except Exception as e:
            print(f"Warning: Failed to load {csv_file}: {e}")
            continue
    
    if not all_data:
        raise ValueError("No valid data loaded from CSV files")
    
    combined = pd.concat(all_data, ignore_index=True)
    return combined


def main() -> None:
    """Main execution function."""
    args = parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Extract configuration
    columns = config['columns']
    ref_point = np.array(config['ref_point'])
    maximize = config.get('maximize', True)
    input_pattern = config.get('input_pattern', 'outputs/metrics/*.csv')
    out_dir = Path(config.get('out_dir', 'outputs/pareto'))
    labels = config.get('labels', columns)
    
    # Create output directory
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading metrics from: {input_pattern}")
    
    # Load data
    df = load_metrics_from_csvs(input_pattern, columns)
    print(f"Loaded {len(df)} data points from {len(glob.glob(input_pattern))} files")
    
    # Extract points matrix
    points = df[columns].values.astype(np.float64)
    
    # Sign flip if minimizing (convert to maximization)
    if not maximize:
        points = -points
        ref_point = -ref_point
    
    # Compute Pareto front
    print("\nComputing Pareto front...")
    front_indices = pareto_front(points, maximize=True)
    front_points = points[front_indices]
    
    print(f"Found {len(front_indices)} points on Pareto front")
    print(f"  (out of {len(points)} total points)")
    
    # Compute hypervolume
    print("\nComputing hypervolume...")
    hv = hypervolume(front_points, ref_point, maximize=True)
    print(f"Hypervolume: {hv:.4f}")
    
    # Save results
    front_csv_path = out_dir / 'front.csv'
    save_front_csv(points, front_indices, str(front_csv_path), column_names=columns)
    print(f"\nSaved Pareto front to: {front_csv_path}")
    
    # Create plot
    plot_path = out_dir / 'pareto_plot.png'
    plot_pareto(points, front_indices, str(plot_path), labels=labels, maximize=True)
    print(f"Saved plot to: {plot_path}")
    
    # Print summary table
    print("\n" + "=" * 80)
    print("Pareto Front Summary")
    print("=" * 80)
    print(f"Total points analyzed: {len(points)}")
    print(f"Pareto front size: {len(front_indices)}")
    print(f"Hypervolume: {hv:.6f}")
    print("\nPareto front points:")
    print("-" * 80)
    
    front_df = df.iloc[front_indices][columns + ['_source_file']].copy()
    if not maximize:
        # Flip back for display if we were minimizing
        for col in columns:
            front_df[col] = -front_df[col]
    
    print(front_df.to_string(index=False))
    print("=" * 80)
    
    # Save summary
    summary_path = out_dir / 'summary.txt'
    with open(summary_path, 'w') as f:
        f.write("Pareto Front Analysis Summary\n")
        f.write("=" * 80 + "\n")
        f.write(f"Total points analyzed: {len(points)}\n")
        f.write(f"Pareto front size: {len(front_indices)}\n")
        f.write(f"Hypervolume: {hv:.6f}\n")
        f.write(f"\nReference point: {ref_point}\n")
        f.write(f"Maximize objectives: {maximize}\n")
        f.write("\nPareto front points:\n")
        f.write("-" * 80 + "\n")
        f.write(front_df.to_string(index=False))
    
    print(f"\nSummary saved to: {summary_path}")


if __name__ == '__main__':
    main()
