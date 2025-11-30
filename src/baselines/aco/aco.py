"""Ant Colony Optimization planner for TOP.

This module implements an ACO-based planner that generates routes for
multiple officers to respond to violations.
"""

import numpy as np
import networkx as nx
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from utils.graph import shortest_path_time
from utils.synthetic import Violation


@dataclass
class Route:
    """Route for a single officer."""
    officer_id: str
    nodes: List[Any]  # List of nodes to visit
    total_time: float
    reward: float
    r_vec: Dict[str, float]


@dataclass
class Solution:
    """Complete solution (routes for all officers)."""
    routes: List[Route]
    total_reward: float
    r_vec: Dict[str, float]


class ACOPlanner:
    """Ant Colony Optimization planner for TOP.
    
    Args:
        agent_ids: List of agent IDs
        graph: NetworkX graph
        reward_weights: Dictionary of reward component weights
        alpha: Pheromone weight exponent (default: 1.0)
        beta: Heuristic visibility weight exponent (default: 2.0)
        rho: Evaporation rate (default: 0.1)
        Q: Pheromone deposit amount (default: 100.0)
        iters_per_step: Number of iterations per planning step (default: 20)
        num_ants: Number of ants per iteration (default: 10)
        horizon_H: Planning horizon in minutes (default: 20)
        candidate_k: Number of candidate violations to consider (default: 10)
        seed: Random seed
    """
    
    def __init__(self, agent_ids: List[str], graph: nx.DiGraph,
                 reward_weights: Dict[str, float],
                 alpha: float = 1.0, beta: float = 2.0,
                 rho: float = 0.1, Q: float = 100.0,
                 iters_per_step: int = 20, num_ants: int = 10,
                 horizon_H: int = 20, candidate_k: int = 10,
                 seed: Optional[int] = None) -> None:
        self.agent_ids = agent_ids
        self.G = graph
        self.reward_weights = reward_weights
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.Q = Q
        self.iters_per_step = iters_per_step
        self.num_ants = num_ants
        self.horizon_H = horizon_H
        self.candidate_k = candidate_k
        
        # Initialize RNG
        self.rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
        
        # Initialize pheromone matrix
        self._init_pheromones()
        
        # Best solution tracking
        self.best_solution: Optional[Solution] = None
    
    def _init_pheromones(self) -> None:
        """Initialize pheromone matrix."""
        # Create edge list with indices
        self.edges = list(self.G.edges())
        self.edge_to_idx = {edge: i for i, edge in enumerate(self.edges)}
        
        # Initialize pheromone values (small positive value)
        self.tau = np.ones(len(self.edges)) * 0.1
    
    def _get_visibility(self, u: Any, v: Any) -> float:
        """Compute visibility (heuristic) for edge (u, v).
        
        Args:
            u: Source node
            v: Target node
            
        Returns:
            Visibility value (1 / travel_time)
        """
        travel_min = shortest_path_time(self.G, u, v)
        if travel_min > 0:
            return 1.0 / travel_min
        return 0.0
    
    def _get_transition_prob(self, current_node: Any, candidate_nodes: List[Any],
                             violations_by_node: Dict[Any, List[Violation]],
                             current_time: float) -> np.ndarray:
        """Compute transition probabilities from current node.
        
        Args:
            current_node: Current node
            candidate_nodes: Candidate nodes to consider
            violations_by_node: Violations grouped by node
            current_time: Current simulation time
            
        Returns:
            Probability array for each candidate
        """
        if not candidate_nodes:
            return np.array([])
        
        probs = []
        
        for candidate in candidate_nodes:
            # Check if edge exists
            if not self.G.has_edge(current_node, candidate):
                probs.append(0.0)
                continue
            
            # Get edge index
            edge_idx = self.edge_to_idx.get((current_node, candidate), -1)
            if edge_idx < 0:
                probs.append(0.0)
                continue
            
            # Pheromone
            tau_val = self.tau[edge_idx]
            
            # Visibility
            eta_val = self._get_visibility(current_node, candidate)
            
            # Feasibility check: can we reach violations before they expire?
            feasible = True
            if candidate in violations_by_node:
                violations = violations_by_node[candidate]
                travel_min = shortest_path_time(self.G, current_node, candidate)
                arrival_time = current_time + travel_min
                
                for violation in violations:
                    expiration_time = violation.start_min + violation.life_min
                    if arrival_time > expiration_time:
                        feasible = False
                        break
            
            if not feasible:
                probs.append(0.0)
            else:
                # P ∝ (τ^α)(η^β)
                prob = (tau_val ** self.alpha) * (eta_val ** self.beta)
                probs.append(prob)
        
        probs = np.array(probs)
        
        # Normalize
        if probs.sum() > 0:
            probs = probs / probs.sum()
        else:
            probs = np.ones(len(probs)) / len(probs)
        
        return probs
    
    def _construct_solution(self, current_positions: Dict[str, Any],
                           violations_by_node: Dict[Any, List[Violation]],
                           current_time: float) -> Solution:
        """Construct a single ant solution.
        
        Args:
            current_positions: Current node positions for each officer
            violations_by_node: Violations grouped by node
            current_time: Current simulation time
            
        Returns:
            Complete solution
        """
        routes = []
        total_reward = 0.0
        total_r_vec = {"tickets": 0, "distance": 0, "conflict": 0, "fairness": 0}
        
        # Track used violations to avoid conflicts (shared across officers)
        # Use id() since Violation objects are not hashable
        used_violation_ids = set()
        
        for officer_id in self.agent_ids:
            route_nodes = [current_positions[officer_id]]
            route_time = 0.0
            route_reward = 0.0
            route_r_vec = {"tickets": 0, "distance": 0, "conflict": 0, "fairness": 0}
            
            current_node = current_positions[officer_id]
            t = current_time
            
            # Build route within horizon
            while t < current_time + self.horizon_H:
                # Get candidate violations
                candidates = []
                for node, violations in violations_by_node.items():
                    # Check if node has unused violations
                    unused_violations = [v for v in violations if id(v) not in used_violation_ids]
                    if unused_violations:
                        travel_min = shortest_path_time(self.G, current_node, node)
                        arrival_time = t + travel_min
                        
                        # Check feasibility: can we reach at least one violation before expiration?
                        feasible = any(
                            arrival_time <= v.start_min + v.life_min
                            for v in unused_violations
                        )
                        
                        if feasible:
                            candidates.append(node)
                
                if not candidates:
                    break
                
                # Limit to top-k candidates by visibility
                visibilities = [(c, self._get_visibility(current_node, c)) 
                              for c in candidates]
                visibilities.sort(key=lambda x: x[1], reverse=True)
                top_candidates = [c for c, _ in visibilities[:self.candidate_k]]
                
                # Select next node probabilistically
                probs = self._get_transition_prob(
                    current_node, top_candidates, violations_by_node, t
                )
                
                if len(probs) == 0 or probs.sum() == 0:
                    break
                
                next_idx = self.rng.choice(len(top_candidates), p=probs)
                next_node = top_candidates[next_idx]
                
                # Travel to next node
                travel_min = shortest_path_time(self.G, current_node, next_node)
                # Get edge data (handle both DiGraph and MultiDiGraph)
                edge_data = {}
                if self.G.has_edge(current_node, next_node):
                    if isinstance(self.G, nx.MultiDiGraph):
                        edge_data = list(self.G[current_node][next_node].values())[0]
                    else:
                        edge_data = self.G[current_node][next_node]
                distance_m = edge_data.get('length_m', 100.0)
                
                route_nodes.append(next_node)
                route_time += travel_min
                t += travel_min
                
                # Collect ticket if violation available
                if next_node in violations_by_node:
                    available_violations = [
                        v for v in violations_by_node[next_node]
                        if id(v) not in used_violation_ids
                    ]
                    if available_violations:
                        violation = available_violations[0]
                        used_violation_ids.add(id(violation))
                        route_r_vec["tickets"] += 1
                
                # Distance cost
                route_r_vec["distance"] -= distance_m
                
                # Check horizon
                if t >= current_time + self.horizon_H:
                    break
                
                current_node = next_node
            
            # Compute route reward
            route_reward = (
                self.reward_weights.get("tickets", 1.0) * route_r_vec["tickets"] +
                self.reward_weights.get("distance", -0.1) * route_r_vec["distance"] +
                self.reward_weights.get("conflict", -0.5) * route_r_vec["conflict"]
            )
            
            routes.append(Route(
                officer_id=officer_id,
                nodes=route_nodes,
                total_time=route_time,
                reward=route_reward,
                r_vec=route_r_vec
            ))
            
            total_reward += route_reward
            for key in total_r_vec:
                total_r_vec[key] += route_r_vec[key]
        
        return Solution(routes=routes, total_reward=total_reward, r_vec=total_r_vec)
    
    def _update_pheromones(self, iteration_best: Solution,
                          best_so_far: Optional[Solution] = None) -> None:
        """Update pheromone matrix.
        
        Args:
            iteration_best: Best solution from current iteration
            best_so_far: Best solution found so far (optional)
        """
        # Evaporation
        self.tau = (1 - self.rho) * self.tau
        
        # Deposit on iteration best
        self._deposit_pheromone(iteration_best, self.Q)
        
        # Deposit on best-so-far (elitist)
        if best_so_far is not None:
            self._deposit_pheromone(best_so_far, self.Q)
    
    def _deposit_pheromone(self, solution: Solution, amount: float) -> None:
        """Deposit pheromone on edges used in solution.
        
        Args:
            solution: Solution to reward
            amount: Pheromone amount to deposit
        """
        for route in solution.routes:
            for i in range(len(route.nodes) - 1):
                u, v = route.nodes[i], route.nodes[i + 1]
                edge_idx = self.edge_to_idx.get((u, v), -1)
                if edge_idx >= 0:
                    self.tau[edge_idx] += amount / len(route.nodes)
    
    def propose_actions(self, current_positions: Dict[str, Any],
                       violations_by_node: Dict[Any, List[Violation]],
                       current_time: float) -> Dict[str, Any]:
        """Run ACO and propose next actions for each officer.
        
        Args:
            current_positions: Current node positions
            violations_by_node: Violations grouped by node
            current_time: Current simulation time
            
        Returns:
            Dictionary of proposed actions (first hop from best solution)
        """
        # Run ACO iterations
        iteration_best = None
        
        for iteration in range(self.iters_per_step):
            # Generate ant solutions
            solutions = []
            for _ in range(self.num_ants):
                solution = self._construct_solution(
                    current_positions, violations_by_node, current_time
                )
                solutions.append(solution)
            
            # Find iteration best
            if iteration == 0:
                iteration_best = solutions[0]
            else:
                for sol in solutions:
                    if sol.total_reward > iteration_best.total_reward:
                        iteration_best = sol
            
            # Update best-so-far
            if self.best_solution is None:
                self.best_solution = iteration_best
            elif iteration_best.total_reward > self.best_solution.total_reward:
                self.best_solution = iteration_best
            
            # Update pheromones
            self._update_pheromones(iteration_best, self.best_solution)
        
        # Extract first hop from best solution
        actions = {}
        for route in self.best_solution.routes:
            if len(route.nodes) > 1:
                # Map next node to action index
                current = route.nodes[0]
                next_node = route.nodes[1]
                
                # Get outgoing neighbors
                outgoing = list(self.G.successors(current))
                if next_node in outgoing:
                    action = outgoing.index(next_node)
                else:
                    action = len(outgoing)  # WAIT
            else:
                out_degree = self.G.out_degree(route.nodes[0])
                action = out_degree  # WAIT (last index = N_out)
            
            actions[route.officer_id] = action
        
        return actions
