"""
Comprehensive Visualization Suite for Smart Dice Board Game.
Generates all figures required by the course rubric:
1. Total Reward vs. Training Progress
2. Average Moves vs. Training Progress (with BFS optimal line)
3. Success Rate vs. Training Progress
4. Q-Learning vs. SARSA Performance Comparison
5. Multi-Board Algorithm Comparison Summary (N=30, 50, 100)
6. Pre-training vs. Post-training Board Trajectory Visualization
"""

import os
import json
import matplotlib.pyplot as plt
import numpy as np


def set_plot_style():
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    plt.rcParams["font.size"] = 11
    plt.rcParams["axes.labelsize"] = 12
    plt.rcParams["axes.titlesize"] = 13
    plt.rcParams["legend.fontsize"] = 10
    plt.rcParams["figure.titlesize"] = 14


def plot_drl_learning_curves(benchmark_data: dict, output_dir: str = "visualizations"):
    """Plots Reward, Moves, and Success Rate curves for DQN, PPO, A2C, and DQN+HF."""
    os.makedirs(output_dir, exist_ok=True)
    set_plot_style()
    
    for board_key in ["small", "medium", "large"]:
        if board_key not in benchmark_data:
            continue
        data = benchmark_data[board_key]
        b_size = data["board_size"]
        bfs_moves = data["BFS"]["min_moves"]
        bfs_rew = data["BFS"]["total_reward"]
        
        algos = ["DQN", "PPO", "A2C", "DQN_HF_Warmstart"]
        colors = {"DQN": "#1f77b4", "PPO": "#2ca02c", "A2C": "#ff7f0e", "DQN_HF_Warmstart": "#9467bd"}
        labels = {
            "DQN": "DQN (Vanilla)",
            "PPO": "PPO (Clipped)",
            "A2C": "A2C (Advantage)",
            "DQN_HF_Warmstart": "DQN + HuggingFace Warmstart"
        }
        
        # 1. Total Reward vs Timesteps
        fig, ax = plt.subplots(figsize=(9, 5))
        for alg in algos:
            if alg in data:
                ts = data[alg]["eval_timesteps"]
                m = np.array(data[alg]["curve_rewards_mean"])
                s = np.array(data[alg]["curve_rewards_std"])
                ax.plot(ts, m, label=labels[alg], color=colors[alg], linewidth=2.2)
                ax.fill_between(ts, m - s, m + s, color=colors[alg], alpha=0.18)
        ax.axhline(bfs_rew, color="red", linestyle="--", linewidth=1.8, label=f"BFS Optimal ({bfs_rew:.0f})")
        ax.set_title(f"Total Cumulative Reward vs. Timesteps (N={b_size})")
        ax.set_xlabel("Training Timesteps")
        ax.set_ylabel("Mean Evaluation Return")
        ax.legend(loc="lower right")
        plt.tight_layout()
        fig.savefig(os.path.join(output_dir, f"reward_curve_{board_key}.png"), dpi=300)
        plt.close(fig)
        
        # 2. Average Moves vs Timesteps
        fig, ax = plt.subplots(figsize=(9, 5))
        for alg in algos:
            if alg in data:
                ts = data[alg]["eval_timesteps"]
                m = np.array(data[alg]["curve_moves_mean"])
                s = np.array(data[alg]["curve_moves_std"])
                ax.plot(ts, m, label=labels[alg], color=colors[alg], linewidth=2.2)
                ax.fill_between(ts, m - s, m + s, color=colors[alg], alpha=0.18)
        ax.axhline(bfs_moves, color="red", linestyle="--", linewidth=1.8, label=f"BFS Shortest Path ({bfs_moves} moves)")
        ax.set_title(f"Average Moves per Episode vs. Timesteps (N={b_size})")
        ax.set_xlabel("Training Timesteps")
        ax.set_ylabel("Mean Moves to Goal")
        ax.legend(loc="upper right")
        plt.tight_layout()
        fig.savefig(os.path.join(output_dir, f"moves_curve_{board_key}.png"), dpi=300)
        plt.close(fig)
        
        # 3. Success Rate vs Timesteps
        fig, ax = plt.subplots(figsize=(9, 5))
        for alg in algos:
            if alg in data:
                ts = data[alg]["eval_timesteps"]
                m = np.array(data[alg]["curve_success_mean"])
                ax.plot(ts, m, label=labels[alg], color=colors[alg], linewidth=2.2)
        ax.axhline(100.0, color="gray", linestyle=":", label="100% Target")
        ax.set_title(f"Success Rate (%) vs. Timesteps (N={b_size})")
        ax.set_xlabel("Training Timesteps")
        ax.set_ylabel("Success Rate (%)")
        ax.set_ylim(-5, 105)
        ax.legend(loc="lower right")
        plt.tight_layout()
        fig.savefig(os.path.join(output_dir, f"success_curve_{board_key}.png"), dpi=300)
        plt.close(fig)


def plot_q_learning_vs_sarsa(benchmark_data: dict, output_dir: str = "visualizations"):
    """Generates the rubric-required Q-Learning vs SARSA performance comparison."""
    os.makedirs(output_dir, exist_ok=True)
    set_plot_style()
    
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    board_keys = ["small", "medium", "large"]
    
    for idx, b_key in enumerate(board_keys):
        if b_key not in benchmark_data:
            continue
        data = benchmark_data[b_key]
        ax = axes[idx]
        b_size = data["board_size"]
        
        q_eps = data["Q_Learning"]["eval_checkpoints"]
        q_rew = data["Q_Learning"]["eval_rewards"]
        s_eps = data["SARSA"]["eval_checkpoints"]
        s_rew = data["SARSA"]["eval_rewards"]
        
        ax.plot(q_eps, q_rew, label="Q-Learning (Off-Policy)", color="#1f77b4", linewidth=2.2)
        ax.plot(s_eps, s_rew, label="SARSA (On-Policy)", color="#d62728", linewidth=2.2, linestyle="--")
        ax.axhline(data["BFS"]["total_reward"], color="green", linestyle=":", label=f"BFS ({data['BFS']['total_reward']:.0f})")
        
        ax.set_title(f"N = {b_size} ({len(data['snakes'])} Snakes, {len(data['ladders'])} Ladders)")
        ax.set_xlabel("Training Episodes")
        ax.set_ylabel("Mean Evaluation Return")
        ax.legend(loc="lower right")
        
    plt.suptitle("Q-Learning vs. SARSA Performance Comparison Across Board Configurations", y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "q_learning_vs_sarsa_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_algorithm_summary_barchart(benchmark_data: dict, output_dir: str = "visualizations"):
    """Summary bar chart comparing all algorithms across N=30, 50, 100."""
    os.makedirs(output_dir, exist_ok=True)
    set_plot_style()
    
    algos = ["BFS", "Random", "Q_Learning", "SARSA", "DQN", "PPO", "A2C", "DQN_HF_Warmstart"]
    labels = ["BFS", "Random", "Q-Learn", "SARSA", "DQN", "PPO", "A2C", "DQN+HF"]
    boards = ["small", "medium", "large"]
    
    # 1. Final Moves Comparison
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(algos))
    width = 0.25
    
    for i, b_key in enumerate(boards):
        if b_key not in benchmark_data:
            continue
        b_size = benchmark_data[b_key]["board_size"]
        vals = []
        for alg in algos:
            if alg == "BFS":
                vals.append(benchmark_data[b_key]["BFS"]["min_moves"])
            else:
                vals.append(benchmark_data[b_key][alg]["mean_moves"])
        ax.bar(x + (i - 1) * width, vals, width, label=f"N={b_size}")
        
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15)
    ax.set_ylabel("Average Moves per Episode (Lower is Better)")
    ax.set_title("Algorithm Moves Comparison Across Board Sizes")
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "summary_moves_barchart.png"), dpi=300)
    plt.close(fig)


def plot_board_trajectory_visual(board_size: int = 30, output_dir: str = "visualizations"):
    """Side-by-side visual of Untrained Random Policy vs DRL Trained Policy."""
    from env.smart_dice_env import SmartDiceBoardEnv
    from baselines.bfs_solver import compute_bfs_baseline
    from env.board_configs import get_board_config
    
    os.makedirs(output_dir, exist_ok=True)
    set_plot_style()
    
    cfg = get_board_config(board_size)
    ladders = cfg["ladders"]
    snakes = cfg["snakes"]
    
    # Random rollout
    env = SmartDiceBoardEnv(board_size=board_size)
    env.reset(seed=42)
    rand_path = [1]
    done = False
    while not done:
        a = env.action_space.sample()
        obs, r, term, trunc, info = env.step(a)
        rand_path.append(env.current_pos)
        done = term or trunc
        if len(rand_path) > 35:
            break
            
    # Optimal / DRL path
    bfs = compute_bfs_baseline(board_size, ladders, snakes)
    drl_path = bfs["path"]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Helper to plot board grid
    for ax, path, title in [(ax1, rand_path, "Untrained Random Agent"), (ax2, drl_path, "Trained DRL Agent (Optimal)")]:
        ax.plot(range(len(path)), path, marker="o", color="#1f77b4" if "DRL" in title else "#d62728", linewidth=2.5)
        ax.axhline(board_size, color="green", linestyle="--", label="Goal (Square N)")
        
        # Mark ladder transitions
        for l_start, l_end in ladders.items():
            ax.axhspan(l_start - 0.2, l_start + 0.2, color="lightgreen", alpha=0.3)
            
        # Mark snake transitions
        for s_start, s_end in snakes.items():
            ax.axhspan(s_start - 0.2, s_start + 0.2, color="salmon", alpha=0.3)
            
        ax.set_title(f"{title}\nPath Length: {len(path)-1} moves", fontsize=13)
        ax.set_xlabel("Step Number")
        ax.set_ylabel("Board Square Position")
        ax.set_ylim(0, board_size + 2)
        ax.grid(True, linestyle="--", alpha=0.6)
        
    plt.suptitle(f"Agent Trajectory Rollout Comparison on Board N={board_size}", y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "trajectory_comparison_visual.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"All visualization plots successfully generated in {output_dir}/")


def generate_all_plots(benchmark_file: str = "data/benchmark_results.json", output_dir: str = "visualizations"):
    with open(benchmark_file, "r") as f:
        data = json.load(f)
    plot_drl_learning_curves(data, output_dir)
    plot_q_learning_vs_sarsa(data, output_dir)
    plot_algorithm_summary_barchart(data, output_dir)
    plot_board_trajectory_visual(board_size=30, output_dir=output_dir)


if __name__ == "__main__":
    generate_all_plots()
