"""
Hugging Face Dataset Integration for Offline Pretraining & DRL Warm-Starting:
1. Behavioral Cloning (Imitation Learning) on real HF dataset trajectories.
2. Experience Replay Buffer Pre-population for DQN (Offline-to-Online RL).
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from typing import Dict, Any, Tuple
from datasets import load_from_disk
from stable_baselines3 import DQN
from env.smart_dice_env import SmartDiceBoardEnv


class PolicyNetwork(nn.Module):
    """PyTorch MLP Policy Network for Behavioral Cloning."""
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_actions: int = 6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_behavioral_cloning(
    board_size: int = 30,
    hf_dataset_path: str = "data/huggingface_snakes_ladders_dataset",
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 1e-3,
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
) -> Tuple[PolicyNetwork, Dict[str, Any]]:
    """
    Trains a Behavioral Cloning policy using expert & high-quality transitions
    from the Hugging Face dataset.
    """
    ds = load_from_disk(hf_dataset_path)
    train_data = ds["train"].filter(lambda ex: ex["board_size"] == board_size)
    
    # Extract features: normalized state and action index
    states = np.array([[(x - 1) / (board_size - 1)] for x in train_data["current_square"]], dtype=np.float32)
    actions = np.array(train_data["action_idx"], dtype=np.int64)
    
    x_tensor = torch.tensor(states, dtype=torch.float32)
    y_tensor = torch.tensor(actions, dtype=torch.long)
    
    loader = DataLoader(TensorDataset(x_tensor, y_tensor), batch_size=batch_size, shuffle=True)
    
    model = PolicyNetwork(input_dim=1, hidden_dim=64, num_actions=6).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    epoch_losses = []
    epoch_accs = []
    
    for ep in range(epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * len(by)
            preds = logits.argmax(dim=-1)
            correct += (preds == by).sum().item()
            total += len(by)
            
        epoch_losses.append(total_loss / total)
        epoch_accs.append(correct / total)
        
    # Evaluate BC Policy in Environment
    env = SmartDiceBoardEnv(board_size=board_size, obs_type="scalar")
    eval_rewards = []
    eval_moves = []
    eval_success = []
    
    model.eval()
    for eval_ep in range(50):
        obs, info = env.reset(seed=5000 + eval_ep)
        done = False
        ep_rew = 0.0
        moves = 0
        while not done:
            with torch.no_grad():
                inp = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(device)
                act = model(inp).argmax(dim=-1).item()
            obs, r, term, trunc, info = env.step(act)
            ep_rew += r
            moves += 1
            done = term or trunc
        eval_rewards.append(ep_rew)
        eval_moves.append(moves)
        eval_success.append(1.0 if term else 0.0)
        
    metrics = {
        "final_loss": epoch_losses[-1],
        "final_acc": epoch_accs[-1],
        "eval_mean_reward": float(np.mean(eval_rewards)),
        "eval_mean_moves": float(np.mean(eval_moves)),
        "eval_success_rate": float(np.mean(eval_success) * 100.0)
    }
    return model, metrics


def warm_start_dqn_from_hf(
    env: SmartDiceBoardEnv,
    dqn_model: DQN,
    hf_dataset_path: str = "data/huggingface_snakes_ladders_dataset",
    num_samples: int = 1000
):
    """
    Pre-populates the DQN replay buffer with real transitions from the Hugging Face dataset.
    This gives the DQN model immediate offline experiential priors.
    """
    ds = load_from_disk(hf_dataset_path)
    board_size = env.board_size
    train_data = ds["train"].filter(lambda ex: ex["board_size"] == board_size)
    
    sample_indices = np.random.choice(len(train_data), min(num_samples, len(train_data)), replace=False)
    
    for idx in sample_indices:
        item = train_data[int(idx)]
        curr_sq = item["current_square"]
        next_sq = item["next_square"]
        act_idx = item["action_idx"]
        rew = item["reward"]
        done = item["terminated"]
        
        # Format obs as expected by env
        if env.obs_type == "one_hot":
            obs = np.zeros((1, board_size), dtype=np.float32)
            obs[0, curr_sq - 1] = 1.0
            next_obs = np.zeros((1, board_size), dtype=np.float32)
            next_obs[0, next_sq - 1] = 1.0
        else:
            obs = np.array([[(curr_sq - 1) / (board_size - 1)]], dtype=np.float32)
            next_obs = np.array([[(next_sq - 1) / (board_size - 1)]], dtype=np.float32)
        
        dqn_model.replay_buffer.add(
            obs=obs,
            next_obs=next_obs,
            action=np.array([act_idx]),
            reward=np.array([rew], dtype=np.float32),
            done=np.array([done], dtype=bool),
            infos=[{}]
        )
    print(f"Pre-populated DQN replay buffer with {len(sample_indices)} transitions from Hugging Face dataset.")


if __name__ == "__main__":
    print("=== Testing Behavioral Cloning on HF Dataset (N=30) ===")
    model, metrics = train_behavioral_cloning(board_size=30, epochs=20)
    print(f"BC Training Accuracy: {metrics['final_acc'] * 100:.1f}%")
    print(f"BC Evaluation Success Rate: {metrics['eval_success_rate']:.1f}%")
    print(f"BC Mean Moves: {metrics['eval_mean_moves']:.1f} (Optimal is 3.0)")
    print(f"BC Mean Return: {metrics['eval_mean_reward']:.1f}")
