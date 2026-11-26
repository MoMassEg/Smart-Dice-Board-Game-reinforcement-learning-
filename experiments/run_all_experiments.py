"""
Master Experiment Runner:
Executes the full comparative benchmark across three board configurations:
1. Exp 1: Small Board (N=30)
2. Exp 2: Medium Board (N=50)
3. Exp 3: Large Board (N=100)

Evaluates:
- BFS Theoretical Upper Bound
- Uniform Random Policy Lower Bound
- Tabular Q-Learning
- Tabular SARSA
- DQN (Deep Q-Network)
- PPO (Proximal Policy Optimization)
- A2C (Advantage Actor-Critic)
- DQN + Hugging Face Warm-Start (Offline-to-Online RL)

Runs 3 random seeds per algorithm and saves full results to JSON.
"""

import os
import json
import numpy as np
from typing import Dict, Any, List

from env.board_configs import BOARD_CONFIGS
from baselines.bfs_solver import compute_bfs_baseline
from baselines.random_baseline import evaluate_random_policy
from baselines.tabular_rl import train_tabular_agent
from drl.train_drl import train_single_drl_run


def run_all_experiments(
    seeds: List[int] = [42, 43, 44],
    drl_timesteps: Dict[int, int] = {30: 10000, 50: 15000, 100: 25000},
    output_file: str = "data/benchmark_results.json"
) -> Dict[str, Any]:
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    all_results = {}
    
    for board_key, cfg in BOARD_CONFIGS.items():
        board_size = cfg["board_size"]
        print(f"\n=======================================================")
        print(f"  RUNNING BENCHMARKS FOR {cfg['description']}")
        print(f"=======================================================")
        
        board_res = {
            "board_size": board_size,
            "description": cfg["description"],
            "ladders": cfg["ladders"],
            "snakes": cfg["snakes"]
        }
        
        # 1. BFS Theoretical Optimal
        print("\n--> [1/6] Computing BFS Optimal Baseline...")
        bfs_data = compute_bfs_baseline(board_size, cfg["ladders"], cfg["snakes"])
        board_res["BFS"] = {
            "min_moves": bfs_data["min_moves"],
            "optimal_path": bfs_data["path"],
            "optimal_actions": bfs_data["actions"],
            "total_reward": bfs_data["total_reward"],
            "success_rate": 100.0
        }
        print(f"    BFS: {bfs_data['min_moves']} moves, {bfs_data['total_reward']} reward")
        
        # 2. Uniform Random Policy Baseline
        print("\n--> [2/6] Evaluating Random Policy Baseline...")
        rand_data = evaluate_random_policy(board_size, num_episodes=150, seed=42)
        board_res["Random"] = {
            "mean_moves": rand_data["mean_moves"],
            "std_moves": rand_data["std_moves"],
            "mean_reward": rand_data["mean_reward"],
            "std_reward": rand_data["std_reward"],
            "success_rate": rand_data["success_rate"]
        }
        print(f"    Random: {rand_data['mean_moves']:.1f} moves, {rand_data['mean_reward']:.1f} reward, {rand_data['success_rate']:.1f}% success")
        
        # 3. Tabular Q-Learning and SARSA
        print("\n--> [3/6] Training Tabular Baselines (Q-Learning & SARSA)...")
        for tab_algo in ["Q_Learning", "SARSA"]:
            tab_runs = []
            for s in seeds:
                res = train_tabular_agent(
                    algo=tab_algo.lower(),
                    board_size=board_size,
                    num_episodes=800 if board_size <= 50 else 1500,
                    seed=s
                )
                tab_runs.append(res)
                
            m_rew = float(np.mean([r["final_eval_reward"] for r in tab_runs]))
            s_rew = float(np.std([r["final_eval_reward"] for r in tab_runs]))
            m_mov = float(np.mean([r["final_eval_moves"] for r in tab_runs]))
            s_mov = float(np.std([r["final_eval_moves"] for r in tab_runs]))
            succ = float(np.mean([r["final_eval_success"] for r in tab_runs]))
            conv_eps = [r["converged_ep"] for r in tab_runs if r["converged_ep"] is not None]
            avg_conv = float(np.mean(conv_eps)) if conv_eps else None
            
            board_res[tab_algo] = {
                "mean_reward": m_rew,
                "std_reward": s_rew,
                "mean_moves": m_mov,
                "std_moves": s_mov,
                "success_rate": succ,
                "converged_episode": avg_conv,
                "eval_checkpoints": tab_runs[0]["eval_checkpoints"],
                "eval_rewards": tab_runs[0]["eval_rewards"],
                "eval_moves": tab_runs[0]["eval_moves"],
                "eval_successes": tab_runs[0]["eval_successes"]
            }
            print(f"    {tab_algo}: Moves={m_mov:.2f} +/- {s_mov:.2f}, Reward={m_rew:.1f} +/- {s_rew:.1f}, Conv={avg_conv}")
            
        # 4. Deep RL Algorithms: DQN, PPO, A2C
        print("\n--> [4/6] Training Deep RL Algorithms (DQN, PPO, A2C)...")
        timesteps = drl_timesteps[board_size]
        for drl_algo in ["DQN", "PPO", "A2C"]:
            drl_runs = []
            for s in seeds:
                print(f"      Training {drl_algo} (seed {s})...")
                res = train_single_drl_run(
                    algo=drl_algo,
                    board_size=board_size,
                    total_timesteps=timesteps,
                    eval_freq=1000,
                    seed=s,
                    use_hf_warmstart=False
                )
                # Omit model object for JSON serialization
                del res["model"]
                drl_runs.append(res)
                
            m_rew = float(np.mean([r["final_mean_reward"] for r in drl_runs]))
            s_rew = float(np.std([r["final_mean_reward"] for r in drl_runs]))
            m_mov = float(np.mean([r["final_mean_moves"] for r in drl_runs]))
            s_mov = float(np.std([r["final_mean_moves"] for r in drl_runs]))
            succ = float(np.mean([r["final_success_rate"] for r in drl_runs]))
            time_avg = float(np.mean([r["wall_clock_time"] for r in drl_runs]))
            conv_ts = [r["converged_timestep"] for r in drl_runs if r["converged_timestep"] is not None]
            avg_conv_ts = float(np.mean(conv_ts)) if conv_ts else None
            
            # Aggregate learning curves (interpolated / averaged across seeds)
            common_ts = drl_runs[0]["eval_timesteps"]
            avg_curve_rew = np.mean([r["eval_rewards_mean"] for r in drl_runs], axis=0).tolist()
            std_curve_rew = np.std([r["eval_rewards_mean"] for r in drl_runs], axis=0).tolist()
            avg_curve_mov = np.mean([r["eval_moves_mean"] for r in drl_runs], axis=0).tolist()
            std_curve_mov = np.std([r["eval_moves_mean"] for r in drl_runs], axis=0).tolist()
            avg_curve_succ = np.mean([r["eval_success_rates"] for r in drl_runs], axis=0).tolist()
            
            board_res[drl_algo] = {
                "mean_reward": m_rew,
                "std_reward": s_rew,
                "mean_moves": m_mov,
                "std_moves": s_mov,
                "success_rate": succ,
                "wall_clock_time": time_avg,
                "converged_timestep": avg_conv_ts,
                "eval_timesteps": common_ts,
                "curve_rewards_mean": avg_curve_rew,
                "curve_rewards_std": std_curve_rew,
                "curve_moves_mean": avg_curve_mov,
                "curve_moves_std": std_curve_mov,
                "curve_success_mean": avg_curve_succ
            }
            print(f"    {drl_algo}: Moves={m_mov:.2f} +/- {s_mov:.2f}, Reward={m_rew:.1f} +/- {s_rew:.1f}, ConvStep={avg_conv_ts}, Time={time_avg:.1f}s")
            
        # 5. Hugging Face Dataset Warmstarted DQN
        print("\n--> [5/6] Training DQN + Hugging Face Warm-Start...")
        hf_runs = []
        for s in seeds:
            res = train_single_drl_run(
                algo="DQN",
                board_size=board_size,
                total_timesteps=timesteps,
                eval_freq=1000,
                seed=s,
                use_hf_warmstart=True
            )
            del res["model"]
            hf_runs.append(res)
            
        m_rew = float(np.mean([r["final_mean_reward"] for r in hf_runs]))
        s_rew = float(np.std([r["final_mean_reward"] for r in hf_runs]))
        m_mov = float(np.mean([r["final_mean_moves"] for r in hf_runs]))
        s_mov = float(np.std([r["final_mean_moves"] for r in hf_runs]))
        succ = float(np.mean([r["final_success_rate"] for r in hf_runs]))
        time_avg = float(np.mean([r["wall_clock_time"] for r in hf_runs]))
        conv_ts = [r["converged_timestep"] for r in hf_runs if r["converged_timestep"] is not None]
        avg_conv_ts = float(np.mean(conv_ts)) if conv_ts else None
        
        common_ts = hf_runs[0]["eval_timesteps"]
        avg_curve_rew = np.mean([r["eval_rewards_mean"] for r in hf_runs], axis=0).tolist()
        std_curve_rew = np.std([r["eval_rewards_mean"] for r in hf_runs], axis=0).tolist()
        avg_curve_mov = np.mean([r["eval_moves_mean"] for r in hf_runs], axis=0).tolist()
        std_curve_mov = np.std([r["eval_moves_mean"] for r in hf_runs], axis=0).tolist()
        avg_curve_succ = np.mean([r["eval_success_rates"] for r in hf_runs], axis=0).tolist()
        
        board_res["DQN_HF_Warmstart"] = {
            "mean_reward": m_rew,
            "std_reward": s_rew,
            "mean_moves": m_mov,
            "std_moves": s_mov,
            "success_rate": succ,
            "wall_clock_time": time_avg,
            "converged_timestep": avg_conv_ts,
            "eval_timesteps": common_ts,
            "curve_rewards_mean": avg_curve_rew,
            "curve_rewards_std": std_curve_rew,
            "curve_moves_mean": avg_curve_mov,
            "curve_moves_std": std_curve_mov,
            "curve_success_mean": avg_curve_succ
        }
        print(f"    DQN+HF: Moves={m_mov:.2f} +/- {s_mov:.2f}, Reward={m_rew:.1f} +/- {s_rew:.1f}, ConvStep={avg_conv_ts}")
        
        all_results[board_key] = board_res

    # Save to disk
    with open(output_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n=======================================================")
    print(f"All benchmarks successfully completed and saved to {output_file}!")
    print(f"=======================================================")
    return all_results


if __name__ == "__main__":
    run_all_experiments()
