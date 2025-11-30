"""Visualization utilities for the TOP simulator."""

from typing import Dict, List, Optional, Any, Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import networkx as nx
from pathlib import Path


class Visualizer:
    """Visualization utilities for the TOP simulator.
    
    This class provides methods for visualizing simulation results,
    environment state, and performance metrics.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        """Initialize the visualizer.
        
        Args:
            config: Optional configuration dictionary
        """
        self.config = config or {}
        self.figsize = (12, 8)
    
    def plot_episode_rewards(self, results_df: pd.DataFrame, save_path: Optional[str] = None) -> None:
        """Plot episode rewards over time.
        
        Args:
            results_df: DataFrame with episode results
            save_path: Optional path to save the plot
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        ax.plot(results_df['episode'], results_df['mean_reward'], 'b-', label='Mean Reward')
        ax.fill_between(
            results_df['episode'], 
            results_df['mean_reward'] - results_df['std_reward'],
            results_df['mean_reward'] + results_df['std_reward'],
            alpha=0.3, color='blue'
        )
        
        ax.set_xlabel('Episode')
        ax.set_ylabel('Reward')
        ax.set_title('Episode Rewards Over Time')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_episode_lengths(self, results_df: pd.DataFrame, save_path: Optional[str] = None) -> None:
        """Plot episode lengths over time.
        
        Args:
            results_df: DataFrame with episode results
            save_path: Optional path to save the plot
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        ax.plot(results_df['episode'], results_df['length'], 'g-', label='Episode Length')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Length')
        ax.set_title('Episode Lengths Over Time')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_environment_graph(self, env: 'TOPEnvironment', save_path: Optional[str] = None) -> None:
        """Plot the environment graph.
        
        Args:
            env: TOP environment instance
            save_path: Optional path to save the plot
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Get graph from environment
        G = env.graph_manager.graph
        
        # Create layout
        if env.graph_manager.graph_type == "grid":
            pos = {(i, j): (j, -i) for i, j in G.nodes()}
        else:
            pos = nx.spring_layout(G)
        
        # Draw graph
        nx.draw_networkx_nodes(G, pos, node_color='lightblue', 
                              node_size=500, ax=ax)
        nx.draw_networkx_edges(G, pos, edge_color='gray', ax=ax)
        nx.draw_networkx_labels(G, pos, ax=ax)
        
        # Draw officer positions
        for i, pos_node in enumerate(env.officer_positions):
            if pos_node in G.nodes():
                nx.draw_networkx_nodes(G, {pos_node: pos[pos_node]}, 
                                     node_color='red', node_size=300, ax=ax)
        
        # Draw violations
        for violation in env.violation_manager.get_active_violations():
            if violation.location in G.nodes():
                nx.draw_networkx_nodes(G, {violation.location: pos[violation.location]}, 
                                     node_color='orange', node_size=200, ax=ax)
        
        ax.set_title('TOP Environment State')
        ax.axis('off')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def create_summary_plots(self, results_df: pd.DataFrame, 
                           output_dir: str = "plots") -> None:
        """Create a set of summary plots.
        
        Args:
            results_df: DataFrame with episode results
            output_dir: Directory to save plots
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Plot rewards
        self.plot_episode_rewards(results_df, str(output_path / "rewards.png"))
        
        # Plot lengths
        self.plot_episode_lengths(results_df, str(output_path / "lengths.png"))
        
        print(f"Plots saved to {output_path}")
    
    def plot_performance_comparison(self, results_dict: Dict[str, pd.DataFrame], 
                                  save_path: Optional[str] = None) -> None:
        """Plot performance comparison between different methods.
        
        Args:
            results_dict: Dictionary mapping method names to results DataFrames
            save_path: Optional path to save the plot
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        for method_name, results_df in results_dict.items():
            ax.plot(results_df['episode'], results_df['mean_reward'], 
                   label=f'{method_name} (Mean)')
        
        ax.set_xlabel('Episode')
        ax.set_ylabel('Reward')
        ax.set_title('Performance Comparison')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()

