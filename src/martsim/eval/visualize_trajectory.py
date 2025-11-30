"""Trajectory visualization utilities for the TOP simulator."""

from typing import Dict, List, Optional, Any, Tuple
import matplotlib.pyplot as plt
import numpy as np
import networkx as nx
from pathlib import Path


def _create_layout(env: Any, G: nx.Graph) -> Dict:
    """Create position layout for graph nodes.
    
    Args:
        env: Environment instance
        G: NetworkX graph
        
    Returns:
        Dictionary mapping nodes to (x, y) positions
    """
    if hasattr(env, 'is_osm_graph') and not env.is_osm_graph:
        # Grid layout: (row, col) -> (col, -row)
        pos = {}
        for node in G.nodes():
            if isinstance(node, tuple) and len(node) == 2:
                position = (node[1], -node[0])
            elif isinstance(node, list) and len(node) == 2:
                position = (node[1], -node[0])
            else:
                position = node
            
            node_tuple = tuple(node) if isinstance(node, list) else node
            pos[node_tuple] = position
            if isinstance(node, list):
                pos[node] = position
        
        # Ensure all G nodes are in pos
        for node in G.nodes():
            node_tuple = tuple(node) if isinstance(node, list) else node
            if node_tuple not in pos:
                if isinstance(node_tuple, tuple) and len(node_tuple) == 2:
                    pos[node_tuple] = (node_tuple[1], -node_tuple[0])
                else:
                    pos[node_tuple] = node_tuple
    else:
        pos = nx.spring_layout(G, k=1, iterations=50)
    
    return pos


def _plot_single_agent_trajectory(agent_id: str, traj: List[Dict[str, Any]],
                                  env: Any, episode: int, show_rewards: bool,
                                  show_violations: bool, ax: plt.Axes) -> None:
    """Plot trajectory for a single agent on the given axes.
    
    Args:
        agent_id: ID of the agent
        traj: List of step data for the agent
        env: Environment instance
        episode: Episode number
        show_rewards: Whether to show reward annotations
        show_violations: Whether to show violations
        ax: Matplotlib axes to draw on
    """
    G = env.G
    pos = _create_layout(env, G)
    
    # Draw graph structure
    nx.draw_networkx_edges(G, pos, edge_color='lightgray', 
                          alpha=0.3, width=0.5, ax=ax)
    nx.draw_networkx_nodes(G, pos, node_color='lightblue', 
                          node_size=100, alpha=0.3, ax=ax)
    
    # Get agent color
    agent_colors = plt.cm.Set3(np.linspace(0, 1, 10))  # Use fixed colormap
    agent_idx = int(agent_id.split('_')[-1]) if '_' in agent_id else 0
    color = agent_colors[agent_idx % len(agent_colors)]
    
    # Extract nodes from trajectory
    nodes = []
    for step in traj:
        node = step.get("node")
        if node is None:
            continue
        node_normalized = tuple(node) if isinstance(node, list) else node
        if node_normalized in pos:
            nodes.append(node_normalized)
        elif node in pos:
            nodes.append(node)
    
    if len(nodes) < 2:
        if nodes:
            single_node = nodes[0]
            nx.draw_networkx_nodes(G, {single_node: pos[single_node]}, 
                                 node_color=color, node_size=300, 
                                 alpha=0.8, ax=ax, label=f'{agent_id}')
        return
    
    # Draw trajectory path
    path_edges = []
    for i in range(len(nodes)-1):
        node1, node2 = nodes[i], nodes[i+1]
        node1_t = tuple(node1) if isinstance(node1, list) else node1
        node2_t = tuple(node2) if isinstance(node2, list) else node2
        if node1_t in G and node2_t in G:
            if G.has_edge(node1_t, node2_t) or G.has_edge(node2_t, node1_t):
                path_edges.append((node1_t, node2_t))
    
    if path_edges:
        nx.draw_networkx_edges(G, pos, edgelist=path_edges, 
                              edge_color=color, width=2, 
                              alpha=0.6, ax=ax, 
                              arrows=True, arrowsize=15, 
                              arrowstyle='->', connectionstyle='arc3,rad=0.1')
    
    # Draw start and end positions as triangles
    if nodes:
        start_node = nodes[0]
        end_node = nodes[-1]
        
        # Convert color to darker shade
        try:
            color_array = np.array(color) if not isinstance(color, np.ndarray) else color
            if len(color_array) >= 3:
                darker_rgb = tuple(max(0.0, min(1.0, float(c) * 0.5)) if i < 3 else 1.0 
                                  for i, c in enumerate(color_array[:4]))
            else:
                darker_rgb = (0.2, 0.2, 0.2, 1.0)
        except (TypeError, IndexError, ValueError):
            darker_rgb = (0.2, 0.2, 0.2, 1.0)
        
        if start_node in pos:
            x, y = pos[start_node]
            ax.scatter(x, y, marker='^', s=500, c=[darker_rgb[:3]], 
                      alpha=1.0, edgecolors='black', linewidths=2,
                      label=f'{agent_id} start', zorder=5)
        
        if end_node in pos and end_node != start_node:
            x, y = pos[end_node]
            ax.scatter(x, y, marker='v', s=500, c=[darker_rgb[:3]], 
                      alpha=1.0, edgecolors='black', linewidths=2,
                      label=f'{agent_id} end', zorder=5)
    
    # Annotate nodes with rewards
    if show_rewards:
        for step in traj:
            node = step.get("node")
            if node is None:
                continue
            node_normalized = tuple(node) if isinstance(node, list) else node
            node_to_use = node_normalized if node_normalized in pos else (node if node in pos else None)
            if node_to_use is None:
                continue
            
            reward = step.get("reward", 0.0)
            r_vec = step.get("r_vec", {})
            tickets = r_vec.get("tickets", 0) if isinstance(r_vec, dict) else 0
            
            if abs(reward) > 0.1 or tickets > 0:
                x, y = pos[node_to_use]
                label = f"{reward:.1f}"
                if tickets > 0:
                    label += f"\n🎫{tickets}"
                ax.annotate(label, (x, y), fontsize=8, 
                           ha='center', va='center',
                           bbox=dict(boxstyle='round,pad=0.3', 
                                   facecolor='yellow', alpha=0.7))
    
    # Show violations
    if show_violations and hasattr(env, 'violations_by_node'):
        violation_nodes = []
        for node, violations in env.violations_by_node.items():
            if violations:
                node_normalized = tuple(node) if isinstance(node, list) else node
                if node_normalized in pos:
                    violation_nodes.append(node_normalized)
                elif node in pos:
                    violation_nodes.append(node)
        
        if violation_nodes:
            violation_pos_dict = {n: pos[n] for n in violation_nodes if n in pos}
            if violation_pos_dict:
                nx.draw_networkx_nodes(G, pos, nodelist=list(violation_pos_dict.keys()),
                                     node_color='orange', node_size=200, 
                                     alpha=0.6, ax=ax, label='Violations')
    
    ax.set_title(f'{agent_id} Trajectory - Episode {episode}', fontsize=14)
    ax.legend(loc='upper right', fontsize=8)
    ax.axis('off')


def plot_trajectory(trajectory_data: Dict[str, List[Dict[str, Any]]],
                   env: Any, episode: int = 0, 
                   show_rewards: bool = True, show_violations: bool = True,
                   save_path: Optional[str] = None,
                   separate_plots: bool = False) -> None:
    """Plot agent trajectories on the environment graph.
    
    Args:
        trajectory_data: Dictionary mapping agent_id to list of step data
        env: Environment instance with graph G
        episode: Episode number for title
        show_rewards: Whether to annotate nodes with reward values
        show_violations: Whether to show violation locations
        save_path: Optional path to save the plot (if separate_plots=True, 
                   will append agent_id to filename)
        separate_plots: If True, create separate plot for each agent
    """
    if separate_plots:
        # Create separate plots for each agent
        for agent_id, traj in trajectory_data.items():
            if not traj:
                continue
            
            # Create figure for this agent
            fig, ax = plt.subplots(figsize=(16, 12))
            _plot_single_agent_trajectory(
                agent_id, traj, env, episode, show_rewards, show_violations, ax
            )
            
            # Save or show
            if save_path:
                # Modify save path to include agent_id
                path_obj = Path(save_path)
                agent_save_path = path_obj.parent / f"{path_obj.stem}_{agent_id}{path_obj.suffix}"
                plt.savefig(agent_save_path, dpi=300, bbox_inches='tight')
                print(f"Trajectory plot saved to {agent_save_path}")
                plt.close(fig)
            else:
                plt.show()
        return
    
    # Original behavior: single plot with all agents
    fig, ax = plt.subplots(figsize=(16, 12))
    
    G = env.G
    pos = _create_layout(env, G)
    
    # Draw graph structure
    nx.draw_networkx_edges(G, pos, edge_color='lightgray', 
                          alpha=0.3, width=0.5, ax=ax)
    nx.draw_networkx_nodes(G, pos, node_color='lightblue', 
                          node_size=100, alpha=0.3, ax=ax)
    
    # Color map for agents
    agent_colors = plt.cm.Set3(np.linspace(0, 1, len(trajectory_data)))
    
    # Plot trajectories for each agent
    for idx, (agent_id, traj) in enumerate(trajectory_data.items()):
        if not traj:
            continue
        
        color = agent_colors[idx]
        # Extract nodes from trajectory
        nodes = []
        for step in traj:
            node = step.get("node")
            if node is None:
                continue
            node_normalized = tuple(node) if isinstance(node, list) else node
            if node_normalized in pos:
                nodes.append(node_normalized)
            elif node in pos:
                nodes.append(node)
        
        if len(nodes) < 2:
            if nodes:
                single_node = nodes[0]
                nx.draw_networkx_nodes(G, {single_node: pos[single_node]}, 
                                 node_color=color, node_size=300, 
                                 alpha=0.8, ax=ax, label=f'{agent_id}')
            continue
        
        # Draw trajectory path
        path_edges = []
        for i in range(len(nodes)-1):
            node1, node2 = nodes[i], nodes[i+1]
            node1_t = tuple(node1) if isinstance(node1, list) else node1
            node2_t = tuple(node2) if isinstance(node2, list) else node2
            if node1_t in G and node2_t in G:
                if G.has_edge(node1_t, node2_t) or G.has_edge(node2_t, node1_t):
                    path_edges.append((node1_t, node2_t))
        
        if path_edges:
            nx.draw_networkx_edges(G, pos, edgelist=path_edges, 
                              edge_color=color, width=2, 
                              alpha=0.6, ax=ax, 
                              arrows=True, arrowsize=15, 
                              arrowstyle='->', connectionstyle='arc3,rad=0.1')
        
        # Draw start and end positions as triangles
        if nodes:
            start_node = nodes[0]
            end_node = nodes[-1]
            
            # Convert color to darker shade
            try:
                color_array = np.array(color) if not isinstance(color, np.ndarray) else color
                if len(color_array) >= 3:
                    darker_rgb = tuple(max(0.0, min(1.0, float(c) * 0.5)) if i < 3 else 1.0 
                                      for i, c in enumerate(color_array[:4]))
                else:
                    darker_rgb = (0.2, 0.2, 0.2, 1.0)
            except (TypeError, IndexError, ValueError):
                darker_rgb = (0.2, 0.2, 0.2, 1.0)
            
            if start_node in pos:
                x, y = pos[start_node]
                ax.scatter(x, y, marker='^', s=500, c=[darker_rgb[:3]], 
                          alpha=1.0, edgecolors='black', linewidths=2,
                          label=f'{agent_id} start', zorder=5)
            
            if end_node in pos and end_node != start_node:
                x, y = pos[end_node]
                ax.scatter(x, y, marker='v', s=500, c=[darker_rgb[:3]], 
                          alpha=1.0, edgecolors='black', linewidths=2,
                          label=f'{agent_id} end', zorder=5)
    
        # Annotate nodes with rewards
        if show_rewards:
            for step in traj:
                node = step.get("node")
                if node is None:
                    continue
                node_normalized = tuple(node) if isinstance(node, list) else node
                node_to_use = node_normalized if node_normalized in pos else (node if node in pos else None)
                if node_to_use is None:
                    continue
                
                reward = step.get("reward", 0.0)
                r_vec = step.get("r_vec", {})
                tickets = r_vec.get("tickets", 0) if isinstance(r_vec, dict) else 0
                
                if abs(reward) > 0.1 or tickets > 0:
                    x, y = pos[node_to_use]
                    label = f"{reward:.1f}"
                    if tickets > 0:
                        label += f"\n🎫{tickets}"
                    ax.annotate(label, (x, y), fontsize=6, 
                               ha='center', va='center',
                               bbox=dict(boxstyle='round,pad=0.3', 
                                       facecolor='yellow', alpha=0.7))
    
    # Show violations
    if show_violations and hasattr(env, 'violations_by_node'):
        violation_nodes = []
        for node, violations in env.violations_by_node.items():
            if violations:
                node_normalized = tuple(node) if isinstance(node, list) else node
                if node_normalized in pos:
                    violation_nodes.append(node_normalized)
                elif node in pos:
                    violation_nodes.append(node)
        
        if violation_nodes:
            violation_pos_dict = {n: pos[n] for n in violation_nodes if n in pos}
            if violation_pos_dict:
                nx.draw_networkx_nodes(G, pos, nodelist=list(violation_pos_dict.keys()),
                                     node_color='orange', node_size=200, 
                                     alpha=0.6, ax=ax, label='Violations')
    
    ax.set_title(f'Agent Trajectories - Episode {episode}', fontsize=14)
    ax.legend(loc='upper right', fontsize=8)
    ax.axis('off')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Trajectory plot saved to {save_path}")
        plt.close(fig)  # Close figure to free memory
    else:
        plt.show()


def plot_trajectory_animation(trajectory_data: Dict[str, List[Dict[str, Any]]],
                             env: Any, episode: int = 0,
                             save_path: Optional[str] = None, 
                             interval: int = 200):
    """Create animated trajectory plot showing step-by-step movement.
    
    Args:
        trajectory_data: Dictionary mapping agent_id to list of step data
        env: Environment instance
        episode: Episode number
        save_path: Optional path to save animation (requires ffmpeg)
        interval: Animation interval in milliseconds
    """
    from matplotlib.animation import FuncAnimation
    
    fig, ax = plt.subplots(figsize=(16, 12))
    
    G = env.G
    
    # Create layout
    if hasattr(env, 'is_osm_graph') and not env.is_osm_graph:
        # Create position dict that supports both tuple and list node formats
        pos = {}
        for node in G.nodes():
            node_tuple = tuple(node) if isinstance(node, list) else node
            if isinstance(node_tuple, tuple) and len(node_tuple) == 2:
                position = (node_tuple[1], -node_tuple[0])
            else:
                position = node_tuple
            # Store position for both tuple and list formats
            pos[node_tuple] = position
            if isinstance(node, list):
                pos[node] = position
            elif isinstance(node, tuple) and node != node_tuple:
                pos[node] = position
    else:
        pos = nx.spring_layout(G, k=1, iterations=50)
    
    # Find max steps
    max_steps = max((len(traj) for traj in trajectory_data.values()), default=0)
    
    # Color map for agents
    agent_colors = plt.cm.Set3(np.linspace(0, 1, len(trajectory_data)))
    
    def animate(step):
        ax.clear()
        
        # Redraw static elements
        nx.draw_networkx_edges(G, pos, edge_color='lightgray', 
                              alpha=0.3, width=0.5, ax=ax)
        nx.draw_networkx_nodes(G, pos, node_color='lightblue', 
                              node_size=100, alpha=0.3, ax=ax)
        
        # Draw trajectories up to current step
        for idx, (agent_id, traj) in enumerate(trajectory_data.items()):
            if step >= len(traj):
                continue
            
            color = agent_colors[idx]
            current_traj = traj[:step+1]
            # Normalize node format (convert list to tuple) for consistent lookup
            nodes = []
            for s in current_traj:
                node = s.get("node")
                if node is None:
                    continue
                node_normalized = tuple(node) if isinstance(node, list) else node
                if node_normalized in pos:
                    nodes.append(node_normalized)
                elif node in pos:
                    nodes.append(node)
            
            if not nodes:
                continue
            
            # Draw path
            if len(nodes) > 1:
                path_edges = [(nodes[i], nodes[i+1]) for i in range(len(nodes)-1)]
                nx.draw_networkx_edges(G, pos, edgelist=path_edges, 
                                      edge_color=color, width=2, 
                                      alpha=0.6, ax=ax, 
                                      arrows=True, arrowsize=10)
            
            # Draw current position
            current_node = nodes[-1]
            x, y = pos[current_node]
            nx.draw_networkx_nodes(G, {current_node: pos[current_node]}, 
                                 node_color=color, node_size=400, 
                                 alpha=0.9, ax=ax)
            
            # Show reward if significant
            current_step = current_traj[-1]
            reward = current_step.get("reward", 0.0)
            tickets = current_step.get("r_vec", {}).get("tickets", 0)
            if abs(reward) > 0.1 or tickets > 0:
                label = f"{reward:.1f}"
                if tickets > 0:
                    label += f"\n🎫{tickets}"
                ax.annotate(label, (x, y), fontsize=8, 
                           ha='center', va='center',
                           bbox=dict(boxstyle='round,pad=0.3', 
                                   facecolor='yellow', alpha=0.8))
        
        ax.set_title(f'Episode {episode} - Step {step}/{max_steps-1}', fontsize=14)
        ax.axis('off')
        
        return []
    
    anim = FuncAnimation(fig, animate, frames=max_steps, 
                        interval=interval, repeat=True, blit=False)
    
    if save_path:
        try:
            anim.save(save_path, writer='ffmpeg', fps=5)
            print(f"Animation saved to {save_path}")
            plt.close(fig)  # Close figure after saving
        except Exception as e:
            print(f"Warning: Could not save animation: {e}")
            plt.close(fig)
    else:
        plt.show()
    return anim

