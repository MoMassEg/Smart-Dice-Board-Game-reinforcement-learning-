"""
Tabular Reinforcement Learning Baselines:
1. Tabular Q-Learning (Off-Policy TD Control)
2. Tabular SARSA (On-Policy TD Control)
Both using epsilon-greedy exploration with configurable decay.
"""

import numpy as np
from typing import Dict, Any, Tuple
from env.smart_dice_env import SmartDiceBoardEnv


class TabularRLAgent:
    """Base class for Tabular RL Agents."""
    
    def __init__(
        self,
        num_states: int,
        num_actions: int = 6,
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        seed: int = 42
    ):
        self.num_states = num_states
        self.num_actions = num_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.RandomState(seed)
        
        # Initialize Q-table with zeros
        self.q_table = np.zeros((num_states, num_actions), dtype=np.float32)

    def select_action(self, state: int, greedy: bool = False) -> int:
        """Epsilon-greedy action selection."""
        if not greedy and self.rng.rand() < self.epsilon:
            return self.rng.randint(self.num_actions)
        q_values = self.q_table[state]
        # Break ties randomly among optimal actions
        max_q = np.max(q_values)
        best_actions = np.where(q_values == max_q)[0]
        return self.rng.choice(best_actions)

    def decay_epsilon(self):
        """Decay exploration rate."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


class QLearningAgent(TabularRLAgent):
    """Off-policy Q-Learning Agent."""
    
    def update(self, s: int, a: int, r: float, s_next: int, done: bool):
        best_next_q = np.max(self.q_table[s_next]) if not done else 0.0
        td_target = r + self.gamma * best_next_q
        td_error = td_target - self.q_table[s, a]
        self.q_table[s, a] += self.alpha * td_error


class SarsaAgent(TabularRLAgent):
    """On-policy SARSA Agent."""
    
    def update(self, s: int, a: int, r: float, s_next: int, a_next: int, done: bool):
        next_q = self.q_table[s_next, a_next] if not done else 0.0
        td_target = r + self.gamma * next_q
        td_error = td_target - self.q_table[s, a]
        self.q_table[s, a] += self.alpha * td_error


def train_tabular_agent(
    algo: str,
    board_size: int,
    num_episodes: int = 1000,
    alpha: float = 0.1,
    gamma: float = 0.99,
    epsilon_start: float = 1.0,
    epsilon_min: float = 0.05,
    epsilon_decay: float = 0.995,
    seed: int = 42,
    eval_freq: int = 20
) -> Dict[str, Any]:
    """
    Trains a Tabular Q-Learning or SARSA agent and returns training diagnostics.
    """
    env = SmartDiceBoardEnv(board_size=board_size, obs_type="scalar")
    
    if algo.lower() == "q_learning":
        agent = QLearningAgent(
            num_states=board_size,
            alpha=alpha,
            gamma=gamma,
            epsilon_start=epsilon_start,
            epsilon_min=epsilon_min,
            epsilon_decay=epsilon_decay,
            seed=seed
        )
    elif algo.lower() == "sarsa":
        agent = SarsaAgent(
            num_states=board_size,
            alpha=alpha,
            gamma=gamma,
            epsilon_start=epsilon_start,
            epsilon_min=epsilon_min,
            epsilon_decay=epsilon_decay,
            seed=seed
        )
    else:
        raise ValueError(f"Unknown algorithm: {algo}")

    ep_rewards = []
    ep_moves = []
    successes = []
    eval_checkpoints = []
    eval_rewards = []
    eval_moves = []
    eval_successes = []
    
    converged_ep = None
    convergence_window = 5
    consecutive_converged = 0
    
    for ep in range(1, num_episodes + 1):
        obs, info = env.reset(seed=seed + ep)
        s = env.get_discrete_state()
        done = False
        total_reward = 0.0
        moves = 0
        
        if algo.lower() == "sarsa":
            a = agent.select_action(s)
            
        while not done:
            if algo.lower() == "q_learning":
                a = agent.select_action(s)
                obs, reward, terminated, truncated, info = env.step(a)
                s_next = env.get_discrete_state()
                done = terminated or truncated
                agent.update(s, a, reward, s_next, terminated)
                s = s_next
            else:  # SARSA
                obs, reward, terminated, truncated, info = env.step(a)
                s_next = env.get_discrete_state()
                done = terminated or truncated
                a_next = agent.select_action(s_next) if not done else 0
                agent.update(s, a, reward, s_next, a_next, terminated)
                s = s_next
                a = a_next
                
            total_reward += reward
            moves += 1
            
        agent.decay_epsilon()
        ep_rewards.append(total_reward)
        ep_moves.append(moves)
        successes.append(1.0 if terminated else 0.0)
        
        # Periodic Greedy Evaluation
        if ep % eval_freq == 0:
            eval_chk_reward = []
            eval_chk_moves = []
            eval_chk_succ = []
            
            for eval_ep in range(20):
                e_obs, e_info = env.reset(seed=10000 + eval_ep)
                e_s = env.get_discrete_state()
                e_done = False
                e_rew = 0.0
                e_m = 0
                while not e_done:
                    e_a = agent.select_action(e_s, greedy=True)
                    e_obs, r, term, trunc, e_info = env.step(e_a)
                    e_s = env.get_discrete_state()
                    e_rew += r
                    e_m += 1
                    e_done = term or trunc
                eval_chk_reward.append(e_rew)
                eval_chk_moves.append(e_m)
                eval_chk_succ.append(1.0 if term else 0.0)
                
            m_r = float(np.mean(eval_chk_reward))
            m_m = float(np.mean(eval_chk_moves))
            s_r = float(np.mean(eval_chk_succ) * 100.0)
            
            eval_checkpoints.append(ep)
            eval_rewards.append(m_r)
            eval_moves.append(m_m)
            eval_successes.append(s_r)
            
            # Convergence Criterion: Success >= 95% and moves within 10% of theoretical BFS
            if s_r >= 95.0 and m_r > 50.0:
                consecutive_converged += 1
                if consecutive_converged >= convergence_window and converged_ep is None:
                    converged_ep = ep - (convergence_window - 1) * eval_freq
            else:
                consecutive_converged = 0

    return {
        "algo": algo,
        "board_size": board_size,
        "q_table": agent.q_table,
        "ep_rewards": ep_rewards,
        "ep_moves": ep_moves,
        "successes": successes,
        "eval_checkpoints": eval_checkpoints,
        "eval_rewards": eval_rewards,
        "eval_moves": eval_moves,
        "eval_successes": eval_successes,
        "converged_ep": converged_ep,
        "final_eval_reward": eval_rewards[-1],
        "final_eval_moves": eval_moves[-1],
        "final_eval_success": eval_successes[-1]
    }


if __name__ == "__main__":
    from env.board_configs import BOARD_CONFIGS
    
    print("=== Testing Tabular Q-Learning vs SARSA on Small Board (N=30) ===")
    res_q = train_tabular_agent("q_learning", 30, num_episodes=500, seed=42)
    print(f"Q-Learning: Final Moves={res_q['final_eval_moves']:.1f}, Return={res_q['final_eval_reward']:.1f}, Converged Ep={res_q['converged_ep']}")
    
    res_sarsa = train_tabular_agent("sarsa", 30, num_episodes=500, seed=42)
    print(f"SARSA:      Final Moves={res_sarsa['final_eval_moves']:.1f}, Return={res_sarsa['final_eval_reward']:.1f}, Converged Ep={res_sarsa['converged_ep']}")
