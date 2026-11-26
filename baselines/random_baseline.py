"""
Uniform Random Policy Baseline for Smart Dice Board Game.
Samples uniform random actions from Gymnasium action_space.
"""

import numpy as np
from typing import Dict, Any
from env.smart_dice_env import SmartDiceBoardEnv


def evaluate_random_policy(
    board_size: int,
    num_episodes: int = 100,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Evaluates the uniform random policy on the specified board size.
    
    Returns:
        dict containing:
            - mean_reward: float
            - std_reward: float
            - mean_moves: float
            - std_moves: float
            - success_rate: float (percentage reached goal before max_steps)
            - episodes_data: list of per-episode metrics
    """
    env = SmartDiceBoardEnv(board_size=board_size, obs_type="scalar")
    rewards = []
    moves = []
    successes = []
    
    for ep in range(num_episodes):
        obs, info = env.reset(seed=seed + ep)
        done = False
        ep_reward = 0.0
        ep_moves = 0
        
        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            ep_moves += 1
            done = terminated or truncated
            
        rewards.append(ep_reward)
        moves.append(ep_moves)
        successes.append(1.0 if terminated else 0.0)
        
    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_moves": float(np.mean(moves)),
        "std_moves": float(np.std(moves)),
        "success_rate": float(np.mean(successes) * 100.0),
        "rewards": rewards,
        "moves": moves
    }


if __name__ == "__main__":
    from env.board_configs import BOARD_CONFIGS
    
    print("=== Uniform Random Policy Baselines ===")
    for key, cfg in BOARD_CONFIGS.items():
        res = evaluate_random_policy(cfg["board_size"], num_episodes=200)
        print(f"\n{cfg['description']}:")
        print(f"  Success Rate: {res['success_rate']:.1f}%")
        print(f"  Mean Moves:   {res['mean_moves']:.2f} +/- {res['std_moves']:.2f}")
        print(f"  Mean Return:  {res['mean_reward']:.2f} +/- {res['std_reward']:.2f}")
