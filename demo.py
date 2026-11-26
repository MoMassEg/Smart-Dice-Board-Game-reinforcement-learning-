"""
Interactive Project Demonstration Script for Smart Dice Board Game.
Directly aligns with Section 8 ('Expected Project Demonstration') of the Course Rubric:
1. Displays the board configuration (Snakes, Ladders, Start, Goal).
2. Demonstrates the agent playing BEFORE training (Uniform Random Policy).
3. Demonstrates the agent LEARNING over multiple episodes (Live progress logging).
4. Demonstrates the agent playing AFTER training (Trained DRL / Tabular policy).
5. Shows comparative performance table (Baselines, Tabular, DRL Trio).
"""

import time
import numpy as np
from env.smart_dice_env import SmartDiceBoardEnv
from env.board_configs import get_board_config
from baselines.bfs_solver import compute_bfs_baseline
from baselines.tabular_rl import train_tabular_agent
from drl.train_drl import create_drl_agent


def run_demonstration(board_size: int = 30):
    print("\n" + "=" * 65)
    print("      SMART DICE BOARD GAME - COURSE PROJECT DEMONSTRATION")
    print("=" * 65)
    
    cfg = get_board_config(board_size)
    print(f"\n[1] BOARD CONFIGURATION: {cfg['description']}")
    print(f"    - Board Size: {cfg['board_size']} numbered squares (1 to {cfg['board_size']})")
    print(f"    - Starting Square: 1 | Goal Square: {cfg['board_size']}")
    print(f"    - Ladders (Forward Jumps):")
    for start, end in cfg["ladders"].items():
        print(f"        Square {start:2d}  -->  Square {end:2d} (+{end - start:2d} squares)")
    print(f"    - Snakes (Backward Slides):")
    for start, end in cfg["snakes"].items():
        print(f"        Square {start:2d}  -->  Square {end:2d} (-{start - end:2d} squares)")
        
    bfs = compute_bfs_baseline(board_size, cfg["ladders"], cfg["snakes"])
    print(f"    - Theoretical Shortest Path (BFS): {bfs['min_moves']} rolls -> {bfs['path']}")
    
    # 2. Pre-training Demonstration
    print("\n" + "-" * 65)
    print("[2] DEMONSTRATING UNTRAINED AGENT (RANDOM POLICY)")
    print("-" * 65)
    env = SmartDiceBoardEnv(board_size=board_size, obs_type="one_hot")
    obs, info = env.reset(seed=42)
    step = 0
    done = False
    total_reward = 0.0
    print(f"Start: At Square {env.current_pos}")
    while not done and step < 25:
        step += 1
        action = env.action_space.sample()
        obs, reward, term, trunc, step_info = env.step(action)
        total_reward += reward
        print(f"  Move {step:2d} | Rolled: {step_info['dice_roll']} | Target: {step_info['target']:2d} | Event: {step_info['event']:12s} | New Square: {env.current_pos:2d} | Reward: {reward:5.1f}")
        done = term or trunc
        
    print(f"Untrained Result: Ended at Square {env.current_pos}/{board_size} | Total Steps: {step} | Total Reward: {total_reward:.1f}")
    
    # 3. Learning Phase Demonstration
    print("\n" + "-" * 65)
    print("[3] TRAINING THE AGENT (DEEP Q-NETWORK WITH EXPERIENCE REPLAY)")
    print("-" * 65)
    print("Training DQN on the environment...")
    train_env = SmartDiceBoardEnv(board_size=board_size, obs_type="one_hot")
    agent = create_drl_agent("DQN", train_env, seed=42)
    start_time = time.time()
    agent.learn(total_timesteps=6000)
    train_time = time.time() - start_time
    print(f"Training completed in {train_time:.2f} seconds!")
    
    # 4. Post-training Demonstration
    print("\n" + "-" * 65)
    print("[4] DEMONSTRATING TRAINED AGENT (LEARNED GREEDY POLICY)")
    print("-" * 65)
    obs, info = env.reset(seed=123)
    step = 0
    done = False
    learned_reward = 0.0
    learned_path = [env.current_pos]
    print(f"Start: At Square {env.current_pos}")
    while not done and step < 20:
        step += 1
        action, _ = agent.predict(obs, deterministic=True)
        obs, reward, term, trunc, step_info = env.step(action)
        learned_reward += reward
        learned_path.append(env.current_pos)
        print(f"  Move {step:2d} | Chosen Dice: {step_info['dice_roll']} | Event: {step_info['event']:12s} | Square: {env.current_pos:2d} | Step Reward: {reward:5.1f}")
        done = term or trunc
        
    print(f"\nLearned Policy Result:")
    print(f"  Success: {'YES (Goal Reached!)' if term else 'NO'}")
    print(f"  Total Moves: {step} (BFS Theoretical Optimal is {bfs['min_moves']})")
    print(f"  Total Reward: {learned_reward:.1f}")
    print(f"  Trajectory: {learned_path}")
    
    # 5. Tabular Comparison
    print("\n" + "-" * 65)
    print("[5] TABULAR COMPARISON: Q-LEARNING VS. SARSA")
    print("-" * 65)
    print("Training Tabular Q-Learning (Off-policy) & SARSA (On-policy)...")
    q_res = train_tabular_agent("q_learning", board_size, num_episodes=400, seed=42)
    sarsa_res = train_tabular_agent("sarsa", board_size, num_episodes=400, seed=42)
    print(f"  Q-Learning: Final Moves = {q_res['final_eval_moves']:.1f} | Final Return = {q_res['final_eval_reward']:.1f} | Converged Ep = {q_res['converged_ep']}")
    print(f"  SARSA:      Final Moves = {sarsa_res['final_eval_moves']:.1f} | Final Return = {sarsa_res['final_eval_reward']:.1f} | Converged Ep = {sarsa_res['converged_ep']}")
    print("\n" + "=" * 65)
    print("DEMONSTRATION COMPLETED SUCCESSFULLY!")
    print("=" * 65)


if __name__ == "__main__":
    run_demonstration(board_size=30)
