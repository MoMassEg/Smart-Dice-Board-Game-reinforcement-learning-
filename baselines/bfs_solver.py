"""
Breadth-First Search (BFS) Optimal Solver for Smart Dice Board Game.
Computes the exact theoretical shortest path (minimum rolls) and trajectory.
"""

from collections import deque
from typing import Dict, List, Tuple, Optional


class BFSSolver:
    """
    Exact BFS Solver on the deterministic Snakes and Ladders directed graph.
    """
    
    def __init__(self, board_size: int, ladders: Dict[int, int], snakes: Dict[int, int]):
        self.board_size = board_size
        self.ladders = ladders
        self.snakes = snakes
        
    def solve(self, start_pos: int = 1) -> Dict[str, any]:
        """
        Finds the shortest path from start_pos to board_size using BFS.
        
        Returns:
            dict containing:
                - min_moves: int (minimum number of dice rolls)
                - path: List[int] (visited squares from start to goal)
                - actions: List[int] (dice values 1..6 chosen at each step)
                - total_reward: float (cumulative reward under default reward shaping)
        """
        # Queue stores: (current_square, path_so_far, actions_so_far, cumulative_reward)
        queue = deque([(start_pos, [start_pos], [], 0.0)])
        visited = {start_pos: 0}  # square -> min_steps
        
        best_solution = None
        
        while queue:
            curr, path, actions, cum_reward = queue.popleft()
            
            if curr == self.board_size:
                best_solution = {
                    "min_moves": len(actions),
                    "path": path,
                    "actions": actions,
                    "total_reward": cum_reward
                }
                break
                
            for dice in range(1, 7):
                target = curr + dice
                step_reward = -1.0
                
                if target > self.board_size:
                    # Invalid move, agent stays at curr
                    # Skip in BFS as it adds steps with negative reward
                    continue
                elif target == self.board_size:
                    next_sq = self.board_size
                    step_reward = 100.0
                elif target in self.ladders:
                    next_sq = self.ladders[target]
                    step_reward = 20.0
                    if next_sq == self.board_size:
                        step_reward += 100.0
                elif target in self.snakes:
                    next_sq = self.snakes[target]
                    step_reward = -20.0
                else:
                    next_sq = target
                    step_reward = -1.0
                    
                if next_sq not in visited or visited[next_sq] > len(actions) + 1:
                    visited[next_sq] = len(actions) + 1
                    queue.append((
                        next_sq,
                        path + [next_sq],
                        actions + [dice],
                        cum_reward + step_reward
                    ))
                    
        return best_solution


def compute_bfs_baseline(board_size: int, ladders: Dict[int, int], snakes: Dict[int, int]) -> Dict[str, any]:
    solver = BFSSolver(board_size, ladders, snakes)
    return solver.solve()


if __name__ == "__main__":
    from env.board_configs import BOARD_CONFIGS
    
    print("=== BFS Theoretical Optimal Baselines ===")
    for key, cfg in BOARD_CONFIGS.items():
        res = compute_bfs_baseline(cfg["board_size"], cfg["ladders"], cfg["snakes"])
        print(f"\n{cfg['description']}:")
        print(f"  Min Moves (Shortest Path): {res['min_moves']} rolls")
        print(f"  Optimal Actions (Dice):    {res['actions']}")
        print(f"  Square Trajectory:        {res['path']}")
        print(f"  Cumulative Return:        {res['total_reward']}")
