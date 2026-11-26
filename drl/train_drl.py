"""
Deep Reinforcement Learning (DRL) Training Module.
Implements DQN, PPO, and A2C using Stable-Baselines3 (PyTorch).
Tracks evaluation metrics across multiple seeds with defined convergence criteria.
"""

import os
import time
import numpy as np
import torch
from typing import Dict, Any, List, Optional

from stable_baselines3 import DQN, PPO, A2C
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from env.smart_dice_env import SmartDiceBoardEnv
from hf_dataset.hf_pretrain import warm_start_dqn_from_hf


class CustomEvalCallback(BaseCallback):
    """
    Evaluates policy periodically during training and logs:
    - eval_timesteps
    - eval_rewards (mean & std)
    - eval_moves (mean & std)
    - eval_success_rate (%)
    Tracks convergence based on success rate and reward stability.
    """
    def __init__(
        self,
        eval_env: SmartDiceBoardEnv,
        eval_freq: int = 1000,
        n_eval_episodes: int = 20,
        convergence_threshold_succ: float = 95.0,
        verbose: int = 0
    ):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.convergence_threshold_succ = convergence_threshold_succ
        
        self.eval_timesteps = []
        self.eval_rewards_mean = []
        self.eval_rewards_std = []
        self.eval_moves_mean = []
        self.eval_moves_std = []
        self.eval_success_rates = []
        
        self.converged_timestep = None
        self._consecutive_converged = 0
        
    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq == 0:
            ep_rewards = []
            ep_moves = []
            ep_success = []
            
            for i in range(self.n_eval_episodes):
                obs, info = self.eval_env.reset(seed=90000 + i)
                done = False
                tot_reward = 0.0
                moves = 0
                while not done:
                    # Deterministic action selection for clean evaluation
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, r, term, trunc, info = self.eval_env.step(action)
                    tot_reward += r
                    moves += 1
                    done = term or trunc
                    
                ep_rewards.append(tot_reward)
                ep_moves.append(moves)
                ep_success.append(1.0 if term else 0.0)
                
            m_rew = float(np.mean(ep_rewards))
            s_rew = float(np.std(ep_rewards))
            m_mov = float(np.mean(ep_moves))
            s_mov = float(np.std(ep_moves))
            succ = float(np.mean(ep_success) * 100.0)
            
            self.eval_timesteps.append(self.num_timesteps)
            self.eval_rewards_mean.append(m_rew)
            self.eval_rewards_std.append(s_rew)
            self.eval_moves_mean.append(m_mov)
            self.eval_moves_std.append(s_mov)
            self.eval_success_rates.append(succ)
            
            # Check convergence: >= 95% success rate and mean moves close to optimal
            if succ >= self.convergence_threshold_succ and m_rew > 50.0:
                self._consecutive_converged += 1
                if self._consecutive_converged >= 3 and self.converged_timestep is None:
                    self.converged_timestep = self.eval_timesteps[-3]
            else:
                self._consecutive_converged = 0
                
        return True


def create_drl_agent(
    algo: str,
    env: Any,
    learning_rate: float = 1e-3,
    seed: int = 42
):
    """Factory to instantiate DQN, PPO, or A2C with appropriate hyperparameters."""
    algo = algo.upper()
    if algo == "DQN":
        return DQN(
            policy="MlpPolicy",
            env=env,
            learning_rate=learning_rate,
            buffer_size=50000,
            learning_starts=100,
            batch_size=64,
            gamma=0.99,
            exploration_fraction=0.3,
            exploration_initial_eps=1.0,
            exploration_final_eps=0.05,
            target_update_interval=200,
            seed=seed,
            verbose=0
        )
    elif algo == "PPO":
        return PPO(
            policy="MlpPolicy",
            env=env,
            learning_rate=learning_rate,
            n_steps=256,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            seed=seed,
            verbose=0
        )
    elif algo == "A2C":
        return A2C(
            policy="MlpPolicy",
            env=env,
            learning_rate=learning_rate,
            n_steps=16,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.01,
            seed=seed,
            verbose=0
        )
    else:
        raise ValueError(f"Unknown DRL algorithm: {algo}. Must be DQN, PPO, or A2C.")


def train_single_drl_run(
    algo: str,
    board_size: int,
    total_timesteps: int = 15000,
    learning_rate: float = 1e-3,
    eval_freq: int = 1000,
    obs_type: str = "one_hot",
    seed: int = 42,
    use_hf_warmstart: bool = False,
    hf_dataset_path: str = "data/huggingface_snakes_ladders_dataset"
) -> Dict[str, Any]:
    """Train a single DRL algorithm instance and return full logs."""
    train_env = SmartDiceBoardEnv(board_size=board_size, obs_type=obs_type)
    eval_env = SmartDiceBoardEnv(board_size=board_size, obs_type=obs_type)
    
    agent = create_drl_agent(algo, train_env, learning_rate=learning_rate, seed=seed)
    
    # Optional Hugging Face Dataset warm start for DQN
    if algo.upper() == "DQN" and use_hf_warmstart:
        warm_start_dqn_from_hf(train_env, agent, hf_dataset_path=hf_dataset_path, num_samples=1000)
        
    eval_cb = CustomEvalCallback(eval_env, eval_freq=eval_freq, n_eval_episodes=20)
    
    start_time = time.time()
    agent.learn(total_timesteps=total_timesteps, callback=eval_cb)
    wall_clock_time = time.time() - start_time
    
    # Final deterministic evaluation
    final_rewards, final_moves, final_succ = [], [], []
    for i in range(50):
        obs, info = eval_env.reset(seed=80000 + i)
        done = False
        r_tot = 0.0
        m_tot = 0
        while not done:
            action, _ = agent.predict(obs, deterministic=True)
            obs, r, term, trunc, info = eval_env.step(action)
            r_tot += r
            m_tot += 1
            done = term or trunc
        final_rewards.append(r_tot)
        final_moves.append(m_tot)
        final_succ.append(1.0 if term else 0.0)
        
    return {
        "algo": algo,
        "board_size": board_size,
        "seed": seed,
        "wall_clock_time": wall_clock_time,
        "eval_timesteps": eval_cb.eval_timesteps,
        "eval_rewards_mean": eval_cb.eval_rewards_mean,
        "eval_rewards_std": eval_cb.eval_rewards_std,
        "eval_moves_mean": eval_cb.eval_moves_mean,
        "eval_moves_std": eval_cb.eval_moves_std,
        "eval_success_rates": eval_cb.eval_success_rates,
        "converged_timestep": eval_cb.converged_timestep,
        "final_mean_reward": float(np.mean(final_rewards)),
        "final_std_reward": float(np.std(final_rewards)),
        "final_mean_moves": float(np.mean(final_moves)),
        "final_std_moves": float(np.std(final_moves)),
        "final_success_rate": float(np.mean(final_succ) * 100.0),
        "model": agent
    }


if __name__ == "__main__":
    print("=== Quick Sanity Check: Training DQN on Small Board (N=30) ===")
    res = train_single_drl_run("DQN", 30, total_timesteps=10000, eval_freq=1000, seed=42)
    print(f"DQN Trained in {res['wall_clock_time']:.2f}s | Final Moves: {res['final_mean_moves']:.2f} | Final Return: {res['final_mean_reward']:.2f} | Converged: {res['converged_timestep']}")
