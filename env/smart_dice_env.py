"""
Smart Dice Board Game Gymnasium Environment
Compliant with Farama Gymnasium API (gymnasium.Env)
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import random
from typing import Optional, Dict, Any, Tuple

from env.board_configs import get_board_config, BOARD_CONFIGS


class SmartDiceBoardEnv(gym.Env):
    """
    Gymnasium Environment for Smart Dice Board Game (Snakes and Ladders MDP).
    
    State:
        Current square on the board, numbered 1 to N.
    
    Actions:
        Discrete(6):
            0 -> Dice 1
            1 -> Dice 2
            2 -> Dice 3
            3 -> Dice 4
            4 -> Dice 5
            5 -> Dice 6
            
    Transition Dynamics:
        1. target = current_pos + dice_value
        2. Boundary Rule: If target > N, move is rejected. Agent stays at current_pos,
           receives an invalid move penalty (-10), and the episode continues.
        3. Snakes and Ladders:
           - If target is a ladder base, agent advances to ladder top (+20 reward).
           - If target is a snake head, agent drops to snake tail (-20 reward).
             (Unless snake shield is active and used).
           - Landing on normal square receives -1 step penalty.
           - Reaching square N receives +100 goal reward and terminates episode.
        4. Truncation: If episode steps exceed max_steps (default 2*N or 3*N).
    """
    
    metadata = {"render_modes": ["ansi", "human", "rgb_array"], "render_fps": 4}

    def __init__(
        self,
        board_size: int = 30,
        ladders: Optional[Dict[int, int]] = None,
        snakes: Optional[Dict[int, int]] = None,
        max_steps: Optional[int] = None,
        obs_type: str = "scalar",  # "scalar", "one_hot", "discrete", "features"
        reward_shaping: str = "default",  # "default" or "sparse"
        mode: str = "deterministic",  # "deterministic" or "stochastic" (random dice)
        enable_shield: bool = False,  # Challenge 2: limited snake shield
        dynamic_board: bool = False,  # Challenge 3: randomize snakes/ladders each episode
        render_mode: Optional[str] = "ansi"
    ):
        super().__init__()
        
        self.board_size = board_size
        self.obs_type = obs_type
        self.reward_shaping = reward_shaping
        self.mode = mode
        self.enable_shield = enable_shield
        self.dynamic_board = dynamic_board
        self.render_mode = render_mode
        self.max_steps = max_steps if max_steps is not None else 3 * board_size
        
        # Configure initial snakes and ladders
        if ladders is not None and snakes is not None:
            self.initial_ladders = dict(ladders)
            self.initial_snakes = dict(snakes)
        else:
            try:
                cfg = get_board_config(board_size)
                self.initial_ladders = dict(cfg["ladders"])
                self.initial_snakes = dict(cfg["snakes"])
            except ValueError:
                # Default synthetic board if custom size without config
                self.initial_ladders = {int(board_size * 0.1): int(board_size * 0.4)}
                self.initial_snakes = {int(board_size * 0.8): int(board_size * 0.3)}
                
        self.ladders = dict(self.initial_ladders)
        self.snakes = dict(self.initial_snakes)
        
        # Action space: 6 discrete actions corresponding to dice values 1..6
        self.action_space = spaces.Discrete(6)
        
        # Observation space
        if self.obs_type == "scalar":
            # Normalized board position [0.0, 1.0]
            self.observation_space = spaces.Box(
                low=0.0, high=1.0, shape=(1,), dtype=np.float32
            )
        elif self.obs_type == "one_hot":
            # One-hot vector of length N
            self.observation_space = spaces.Box(
                low=0.0, high=1.0, shape=(board_size,), dtype=np.float32
            )
        elif self.obs_type == "discrete":
            # 0-indexed discrete space 0..N-1
            self.observation_space = spaces.Discrete(board_size)
        elif self.obs_type == "features":
            # Vector: [pos/N, dist_to_goal/N, shield_available (0 or 1), step/max_steps]
            self.observation_space = spaces.Box(
                low=0.0, high=1.0, shape=(4,), dtype=np.float32
            )
        else:
            raise ValueError(f"Unknown obs_type: {obs_type}")
            
        # State variables
        self.current_pos = 1
        self.step_count = 0
        self.shield_available = 1 if enable_shield else 0
        self.history = []

    def _generate_dynamic_board(self):
        """Generate randomized valid snakes and ladders for dynamic board challenge."""
        num_snakes = len(self.initial_snakes)
        num_ladders = len(self.initial_ladders)
        available_squares = list(range(2, self.board_size))
        random.shuffle(available_squares)
        
        new_ladders = {}
        new_snakes = {}
        used = set()
        
        # Build ladders (start < end)
        for _ in range(num_ladders):
            candidates = [sq for sq in available_squares if sq not in used and sq < self.board_size - 4]
            if not candidates:
                break
            start = random.choice(candidates)
            valid_ends = [sq for sq in available_squares if sq not in used and sq > start + 3]
            if valid_ends:
                end = random.choice(valid_ends)
                new_ladders[start] = end
                used.add(start)
                used.add(end)
                
        # Build snakes (start > end)
        for _ in range(num_snakes):
            candidates = [sq for sq in available_squares if sq not in used and sq > 5]
            if not candidates:
                break
            start = random.choice(candidates)
            valid_ends = [sq for sq in available_squares if sq not in used and sq < start - 3]
            if valid_ends:
                end = random.choice(valid_ends)
                new_snakes[start] = end
                used.add(start)
                used.add(end)
                
        self.ladders = new_ladders
        self.snakes = new_snakes

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment to initial state (square 1)."""
        super().reset(seed=seed)
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            
        self.current_pos = 1
        self.step_count = 0
        self.shield_available = 1 if self.enable_shield else 0
        self.history = [1]
        
        if self.dynamic_board:
            self._generate_dynamic_board()
        else:
            self.ladders = dict(self.initial_ladders)
            self.snakes = dict(self.initial_snakes)
            
        return self._get_obs(), self._get_info()

    def _get_obs(self) -> Any:
        """Format current observation according to obs_type."""
        if self.obs_type == "scalar":
            return np.array([(self.current_pos - 1) / max(1, self.board_size - 1)], dtype=np.float32)
        elif self.obs_type == "one_hot":
            vec = np.zeros(self.board_size, dtype=np.float32)
            vec[self.current_pos - 1] = 1.0
            return vec
        elif self.obs_type == "discrete":
            return int(self.current_pos - 1)
        elif self.obs_type == "features":
            pos_norm = (self.current_pos - 1) / max(1, self.board_size - 1)
            dist_norm = (self.board_size - self.current_pos) / max(1, self.board_size - 1)
            shield = float(self.shield_available)
            step_norm = self.step_count / max(1, self.max_steps)
            return np.array([pos_norm, dist_norm, shield, step_norm], dtype=np.float32)

    def _get_info(self) -> Dict[str, Any]:
        """Return diagnostic info dictionary."""
        return {
            "position": self.current_pos,
            "step_count": self.step_count,
            "shield_available": self.shield_available,
            "board_size": self.board_size
        }

    def get_discrete_state(self) -> int:
        """Return 0-indexed discrete state (0 to N-1) for Tabular RL."""
        return self.current_pos - 1

    def step(self, action: int) -> Tuple[Any, float, bool, bool, Dict[str, Any]]:
        """
        Execute one step in the environment.
        
        Args:
            action: integer in 0..5
        """
        self.step_count += 1
        
        # Determine dice outcome
        if self.mode == "stochastic":
            # Environment rolls random fair 6-sided die
            dice_value = self.np_random.integers(1, 7)
        else:
            # Core controllable mode: action selects dice value 1..6
            dice_value = int(action) + 1
            
        target = self.current_pos + dice_value
        terminated = False
        event = "normal"
        
        # 1. Boundary Rule: Invalid move beyond board
        if target > self.board_size:
            # Move rejected, stay at current_pos, penalize
            reward = -10.0
            event = "invalid_move"
            # State unchanged
        else:
            # 2. Reached exact goal
            if target == self.board_size:
                self.current_pos = self.board_size
                terminated = True
                event = "goal"
                reward = 100.0
            # 3. Land on ladder
            elif target in self.ladders:
                self.current_pos = self.ladders[target]
                event = "ladder"
                if self.reward_shaping == "default":
                    reward = 20.0
                else:  # sparse reward
                    reward = -1.0
                if self.current_pos == self.board_size:
                    terminated = True
                    reward += 100.0
            # 4. Land on snake
            elif target in self.snakes:
                # Check snake shield
                if self.enable_shield and self.shield_available > 0:
                    # Shield protects agent!
                    self.shield_available -= 1
                    self.current_pos = target
                    event = "shield_avoided_snake"
                    reward = -1.0
                else:
                    self.current_pos = self.snakes[target]
                    event = "snake"
                    if self.reward_shaping == "default":
                        reward = -20.0
                    else:  # sparse reward
                        reward = -1.0
            # 5. Normal square
            else:
                self.current_pos = target
                event = "normal"
                reward = -1.0

        self.history.append(self.current_pos)
        
        # Truncation check
        truncated = False
        if self.step_count >= self.max_steps and not terminated:
            truncated = True

        info = self._get_info()
        info["event"] = event
        info["dice_roll"] = dice_value
        info["target"] = target
        
        if self.render_mode == "human":
            self.render()
            
        return self._get_obs(), float(reward), terminated, truncated, info

    def render(self) -> Optional[str]:
        """Render board state."""
        if self.render_mode == "ansi":
            res = (
                f"[Step {self.step_count:3d}] Pos: {self.current_pos:3d}/{self.board_size} | "
                f"Ladders: {len(self.ladders)} | Snakes: {len(self.snakes)}"
            )
            return res
        elif self.render_mode == "human":
            print(self.render())
        return None
