#!/usr/bin/env python
"""Create and analyze OSM-based TOP environment.

This script loads an OSM graph, creates a TOP environment, and prints
summary statistics about the graph.
"""

import sys
from pathlib import Path
import argparse
import yaml
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from martsim.env.top_env import make_env
from martsim.utils.osm import load_osm_graph, to_top_format
from utils.graph import shortest_path_time


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Create OSM-based TOP environment')
    parser.add_argument(
        '--config', type=str, default='configs/osm.yaml',
        help='Path to config YAML file'
    )
    return parser.parse_args()


def main() -> None:
    """Main execution."""
    args = parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    print("=" * 80)
    print("OSM-based TOP Environment Summary")
    print("=" * 80)
    
    map_config = config.get('map', {})
    map_type = map_config.get('type', 'grid')
    
    if map_type == 'osm':
        # Load OSM graph
        bbox = map_config.get('bbox')
        cache_dir = map_config.get('cache_dir', 'outputs/graphs')
        
        print(f"\nLoading OSM graph...")
        print(f"  BBox: {bbox}")
        print(f"  Cache dir: {cache_dir}")
        
        try:
            G = load_osm_graph(bbox, drive=True, cache_dir=cache_dir)
            G = to_top_format(G)
            
            # Graph statistics
            print(f"\nGraph Statistics:")
            print(f"  Nodes: {len(G.nodes())}")
            print(f"  Edges: {len(G.edges())}")
            
            # Average degree
            in_degrees = [G.in_degree(n) for n in G.nodes()]
            out_degrees = [G.out_degree(n) for n in G.nodes()]
            avg_in_degree = np.mean(in_degrees) if in_degrees else 0
            avg_out_degree = np.mean(out_degrees) if out_degrees else 0
            
            print(f"  Avg in-degree: {avg_in_degree:.2f}")
            print(f"  Avg out-degree: {avg_out_degree:.2f}")
            
            # Edge length statistics
            edge_lengths = [data.get('length_m', 0) for _, _, data in G.edges(data=True)]
            if edge_lengths:
                print(f"  Edge lengths:")
                print(f"    Min: {np.min(edge_lengths):.2f} m")
                print(f"    Max: {np.max(edge_lengths):.2f} m")
                print(f"    Mean: {np.mean(edge_lengths):.2f} m")
                print(f"    Median: {np.median(edge_lengths):.2f} m")
            
            # Travel time statistics
            travel_times = [data.get('travel_min', 0) for _, _, data in G.edges(data=True)]
            if travel_times:
                print(f"  Travel times:")
                print(f"    Min: {np.min(travel_times):.4f} min")
                print(f"    Max: {np.max(travel_times):.4f} min")
                print(f"    Mean: {np.mean(travel_times):.4f} min")
                print(f"    Median: {np.median(travel_times):.4f} min")
            
            # Sample shortest path
            nodes = list(G.nodes())
            if len(nodes) >= 2:
                src, dst = nodes[0], nodes[-1]
                path_time = shortest_path_time(G, src, dst)
                print(f"\n  Sample shortest path:")
                print(f"    From node {src} to node {dst}")
                print(f"    Travel time: {path_time:.4f} min")
            
            # Create environment
            print(f"\nCreating TOP environment...")
            env = make_env(config)
            
            print(f"  Environment created successfully!")
            print(f"  Agents: {len(env.agents)}")
            print(f"  Graph nodes: {len(env.G.nodes())}")
            print(f"  Graph edges: {len(env.G.edges())}")
            
            # Test reset
            print(f"\nTesting environment reset...")
            obs = env.reset(seed=42)
            print(f"  Reset successful: {len(obs)} observations")
            
            # Test step
            print(f"\nTesting environment step...")
            actions = {agent_id: 0 for agent_id in env.agents}
            obs, rewards, term, trunc, infos = env.step(actions)
            print(f"  Step successful: rewards = {rewards}")
            
        except ImportError:
            print("\nERROR: osmnx is not installed.")
            print("Install it with: pip install osmnx")
        except Exception as e:
            print(f"\nERROR: {e}")
            import traceback
            traceback.print_exc()
    else:
        print(f"\nMap type is '{map_type}', not 'osm'")
        print("Set map.type='osm' in config to use OSM graphs")
    
    print("\n" + "=" * 80)


if __name__ == '__main__':
    main()

