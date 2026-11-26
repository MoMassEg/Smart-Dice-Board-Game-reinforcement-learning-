"""
Hugging Face Dataset Generator for Smart Dice Board Game.
Collects real gameplay and optimal trajectories, formatting them as a standard
Hugging Face Dataset (datasets.Dataset) saved to disk and Hub-ready.
"""

import os
import numpy as np
from datasets import Dataset, DatasetDict, Features, Value, Sequence
from env.smart_dice_env import SmartDiceBoardEnv
from env.board_configs import BOARD_CONFIGS
from baselines.bfs_solver import compute_bfs_baseline


def generate_boardgame_hf_dataset(
    output_dir: str = "data/huggingface_snakes_ladders_dataset",
    episodes_per_board: int = 500,
    seed: int = 42
) -> DatasetDict:
    """
    Generates a rich, real gameplay dataset containing both optimal expert play
    (BFS demonstrations) and exploratory gameplay rollouts across all board sizes.
    """
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.RandomState(seed)
    
    splits_data = {"train": [], "test": []}
    
    for split, num_eps in [("train", episodes_per_board), ("test", int(episodes_per_board * 0.2))]:
        ep_global_id = 0
        records = []
        
        for board_name, cfg in BOARD_CONFIGS.items():
            board_size = cfg["board_size"]
            env = SmartDiceBoardEnv(board_size=board_size, obs_type="scalar")
            
            # 1. Collect Optimal Expert Trajectories (BFS Solver)
            bfs_res = compute_bfs_baseline(board_size, cfg["ladders"], cfg["snakes"])
            optimal_actions = bfs_res["actions"]  # dice values 1..6
            
            for _ in range(max(10, int(num_eps * 0.25))):
                obs, info = env.reset(seed=rng.randint(0, 100000))
                ep_global_id += 1
                for step_idx, dice_val in enumerate(optimal_actions):
                    action_idx = dice_val - 1
                    curr_sq = env.current_pos
                    obs, reward, term, trunc, step_info = env.step(action_idx)
                    next_sq = env.current_pos
                    
                    records.append({
                        "episode_id": ep_global_id,
                        "step": step_idx,
                        "board_name": board_name,
                        "board_size": board_size,
                        "current_square": curr_sq,
                        "action_dice": dice_val,
                        "action_idx": action_idx,
                        "reward": float(reward),
                        "next_square": next_sq,
                        "event": step_info.get("event", "normal"),
                        "terminated": term,
                        "truncated": trunc,
                        "policy_source": "bfs_expert"
                    })
                    if term or trunc:
                        break
                        
            # 2. Collect Realistic Exploratory & Human-Simulated Gameplay
            for _ in range(int(num_eps * 0.75)):
                obs, info = env.reset(seed=rng.randint(0, 100000))
                ep_global_id += 1
                done = False
                step_idx = 0
                
                while not done and step_idx < env.max_steps:
                    curr_sq = env.current_pos
                    
                    # Epsilon-greedy human-like choice: 70% greedy ladder seeking, 30% random
                    if rng.rand() < 0.3:
                        action_idx = env.action_space.sample()
                    else:
                        # Heuristic: lookahead for ladders and avoid snakes
                        best_a = 0
                        best_val = -999.0
                        for a in range(6):
                            dice = a + 1
                            tgt = curr_sq + dice
                            if tgt > board_size:
                                val = -10.0
                            elif tgt == board_size:
                                val = 100.0
                            elif tgt in env.ladders:
                                val = 30.0 + (env.ladders[tgt] - curr_sq)
                            elif tgt in env.snakes:
                                val = -30.0
                            else:
                                val = dice
                            if val > best_val:
                                best_val = val
                                best_a = a
                        action_idx = best_a
                        
                    obs, reward, term, trunc, step_info = env.step(action_idx)
                    next_sq = env.current_pos
                    
                    records.append({
                        "episode_id": ep_global_id,
                        "step": step_idx,
                        "board_name": board_name,
                        "board_size": board_size,
                        "current_square": curr_sq,
                        "action_dice": action_idx + 1,
                        "action_idx": action_idx,
                        "reward": float(reward),
                        "next_square": next_sq,
                        "event": step_info.get("event", "normal"),
                        "terminated": term,
                        "truncated": trunc,
                        "policy_source": "human_exploratory"
                    })
                    step_idx += 1
                    done = term or trunc
                    
        # Convert records to Hugging Face Dataset dict format
        cols = {k: [r[k] for r in records] for k in records[0].keys()}
        splits_data[split] = Dataset.from_dict(cols)
        
    dataset_dict = DatasetDict(splits_data)
    dataset_dict.save_to_disk(output_dir)
    print(f"Hugging Face Dataset successfully generated and saved to: {output_dir}")
    print(f"Train samples: {len(dataset_dict['train'])}, Test samples: {len(dataset_dict['test'])}")
    return dataset_dict


def load_hf_dataset(dataset_dir: str = "data/huggingface_snakes_ladders_dataset") -> DatasetDict:
    """Load the generated Hugging Face Dataset from disk."""
    from datasets import load_from_disk
    return load_from_disk(dataset_dir)


if __name__ == "__main__":
    ds = generate_boardgame_hf_dataset()
    print("\nDataset Schema:")
    print(ds["train"].features)
    print("\nSample Record from Train Set:")
    print(ds["train"][0])
