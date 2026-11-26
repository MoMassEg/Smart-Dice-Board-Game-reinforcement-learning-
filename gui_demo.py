"""
Smart Dice Board Game - Interactive Graphical User Interface (GUI) Demo
Native Tkinter desktop application with visual board grid, animated token,
dice rendering, and live comparison of Random vs. Trained DRL agents.
"""

import tkinter as tk
from tkinter import ttk, messagebox
import time
import math
import numpy as np
import os
import threading

from env.smart_dice_env import SmartDiceBoardEnv
from env.board_configs import BOARD_CONFIGS, get_board_config
from baselines.bfs_solver import compute_bfs_baseline
from drl.train_drl import create_drl_agent


class SmartDiceBoardGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Smart Dice Board Game - DRL Interactive Demo")
        self.root.geometry("1100x720")
        self.root.minsize(950, 650)
        self.root.configure(bg="#1e222d")

        # Set Window Icon
        icon_path = os.path.abspath("assets/dice_icon.ico")
        if os.path.exists(icon_path):
            try:
                self.root.iconbitmap(icon_path)
            except Exception:
                pass

        # Game State
        self.board_key = "small"
        self.board_size = 30
        self.cfg = get_board_config(self.board_size)
        self.env = SmartDiceBoardEnv(board_size=self.board_size, obs_type="one_hot")
        self.current_pos = 1
        self.step_count = 0
        self.total_reward = 0.0
        self.is_playing = False
        self.speed_ms = 400
        
        # Pre-trained cache
        self.trained_agents = {}
        
        # Build UI
        self._build_top_controls()
        self._build_main_layout()
        self.reset_board()

    def _build_top_controls(self):
        ctrl_frame = tk.Frame(self.root, bg="#272c3d", padx=15, pady=10)
        ctrl_frame.pack(fill=tk.X, side=tk.TOP)

        # Title Label
        title_lbl = tk.Label(
            ctrl_frame, text="🎲 Smart Dice Board Game",
            font=("Segoe UI", 14, "bold"), fg="#ffffff", bg="#272c3d"
        )
        title_lbl.pack(side=tk.LEFT, padx=(0, 20))

        # Board Selector
        tk.Label(ctrl_frame, text="Board:", font=("Segoe UI", 10), fg="#a0aec0", bg="#272c3d").pack(side=tk.LEFT, padx=(0, 5))
        self.board_var = tk.StringVar(value="Small (N=30)")
        board_cb = ttk.Combobox(
            ctrl_frame, textvariable=self.board_var,
            values=["Small (N=30)", "Medium (N=50)", "Large (N=100)"],
            state="readonly", width=16
        )
        board_cb.pack(side=tk.LEFT, padx=(0, 20))
        board_cb.bind("<<ComboboxSelected>>", self._on_board_change)

        # Speed Slider
        tk.Label(ctrl_frame, text="Speed:", font=("Segoe UI", 10), fg="#a0aec0", bg="#272c3d").pack(side=tk.LEFT, padx=(0, 5))
        self.speed_scale = tk.Scale(
            ctrl_frame, from_=100, to_=1000, orient=tk.HORIZONTAL,
            showvalue=0, bg="#272c3d", fg="#ffffff", highlightthickness=0,
            command=self._on_speed_change, length=100
        )
        self.speed_scale.set(400)
        self.speed_scale.pack(side=tk.LEFT, padx=(0, 25))

        # Buttons
        self.btn_random = tk.Button(
            ctrl_frame, text="🎲 Play Random", font=("Segoe UI", 10, "bold"),
            bg="#e53e3e", fg="#ffffff", activebackground="#c53030", activeforeground="#ffffff",
            relief=tk.FLAT, padx=12, pady=5, command=self.play_random_policy
        )
        self.btn_random.pack(side=tk.LEFT, padx=5)

        self.btn_drl = tk.Button(
            ctrl_frame, text="🧠 Play Trained DRL", font=("Segoe UI", 10, "bold"),
            bg="#38a169", fg="#ffffff", activebackground="#2f855a", activeforeground="#ffffff",
            relief=tk.FLAT, padx=12, pady=5, command=self.play_drl_policy
        )
        self.btn_drl.pack(side=tk.LEFT, padx=5)

        self.btn_step = tk.Button(
            ctrl_frame, text="⏭️ Step", font=("Segoe UI", 10, "bold"),
            bg="#3182ce", fg="#ffffff", activebackground="#2b6cb0", activeforeground="#ffffff",
            relief=tk.FLAT, padx=12, pady=5, command=self.step_manual
        )
        self.btn_step.pack(side=tk.LEFT, padx=5)

        self.btn_reset = tk.Button(
            ctrl_frame, text="🔄 Reset", font=("Segoe UI", 10),
            bg="#4a5568", fg="#ffffff", activebackground="#2d3748", activeforeground="#ffffff",
            relief=tk.FLAT, padx=10, pady=5, command=self.reset_board
        )
        self.btn_reset.pack(side=tk.LEFT, padx=5)

    def _build_main_layout(self):
        main_frame = tk.Frame(self.root, bg="#1e222d")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        # Left: Board Canvas
        canvas_frame = tk.Frame(main_frame, bg="#181b24", bd=2, relief=tk.GROOVE)
        canvas_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(canvas_frame, bg="#181b24", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda e: self.draw_board())

        # Right: Dashboard & Info
        sidebar = tk.Frame(main_frame, bg="#272c3d", width=340, padx=15, pady=15)
        sidebar.pack(side=tk.RIGHT, fill=tk.Y, padx=(15, 0))
        sidebar.pack_propagate(False)

        # 1. Dice Face Visual Box
        dice_box = tk.LabelFrame(sidebar, text="Dice Outcome", font=("Segoe UI", 10, "bold"), fg="#e2e8f0", bg="#272c3d", padx=10, pady=10)
        dice_box.pack(fill=tk.X, pady=(0, 10))

        self.dice_canvas = tk.Canvas(dice_box, width=70, height=70, bg="#272c3d", highlightthickness=0)
        self.dice_canvas.pack(side=tk.LEFT, padx=10)
        self.draw_dice(1)

        self.dice_val_lbl = tk.Label(dice_box, text="Dice: 1", font=("Segoe UI", 14, "bold"), fg="#63b3ed", bg="#272c3d")
        self.dice_val_lbl.pack(side=tk.LEFT, padx=10)

        # 2. Stats Panel
        stats_box = tk.LabelFrame(sidebar, text="Live Performance Metrics", font=("Segoe UI", 10, "bold"), fg="#e2e8f0", bg="#272c3d", padx=10, pady=10)
        stats_box.pack(fill=tk.X, pady=(0, 10))

        self.lbl_square = self._create_stat_row(stats_box, "Current Square:", "1 / 30", "#ffffff")
        self.lbl_steps = self._create_stat_row(stats_box, "Moves Taken:", "0", "#ffffff")
        self.lbl_reward = self._create_stat_row(stats_box, "Cumulative Reward:", "0.0", "#48bb78")
        self.lbl_event = self._create_stat_row(stats_box, "Last Event:", "Ready", "#ecc94b")

        # 3. BFS Optimal Reference
        bfs_box = tk.LabelFrame(sidebar, text="Theoretical BFS Optimal", font=("Segoe UI", 10, "bold"), fg="#e2e8f0", bg="#272c3d", padx=10, pady=10)
        bfs_box.pack(fill=tk.X, pady=(0, 10))

        self.lbl_bfs_moves = self._create_stat_row(bfs_box, "Minimum Rolls:", "3 moves", "#48bb78")
        self.lbl_bfs_path = self._create_stat_row(bfs_box, "Optimal Path:", "[1, 11, 25, 30]", "#a0aec0")

        # 4. Live Event Log
        log_box = tk.LabelFrame(sidebar, text="Action Log", font=("Segoe UI", 10, "bold"), fg="#e2e8f0", bg="#272c3d", padx=5, pady=5)
        log_box.pack(fill=tk.BOTH, expand=True)

        self.log_text = tk.Text(log_box, bg="#181b24", fg="#cbd5e0", font=("Consolas", 9), relief=tk.FLAT, height=10)
        self.log_text.pack(fill=tk.BOTH, expand=True)

    def _create_stat_row(self, parent, label_text, default_val, val_color):
        row = tk.Frame(parent, bg="#272c3d")
        row.pack(fill=tk.X, pady=2)
        tk.Label(row, text=label_text, font=("Segoe UI", 9), fg="#a0aec0", bg="#272c3d").pack(side=tk.LEFT)
        val_lbl = tk.Label(row, text=default_val, font=("Segoe UI", 9, "bold"), fg=val_color, bg="#272c3d")
        val_lbl.pack(side=tk.RIGHT)
        return val_lbl

    def _on_speed_change(self, val):
        self.speed_ms = int(val)

    def _on_board_change(self, event=None):
        choice = self.board_var.get()
        if "30" in choice:
            self.board_key = "small"
            self.board_size = 30
        elif "50" in choice:
            self.board_key = "medium"
            self.board_size = 50
        else:
            self.board_key = "large"
            self.board_size = 100
        self.cfg = get_board_config(self.board_size)
        self.env = SmartDiceBoardEnv(board_size=self.board_size, obs_type="one_hot")
        self.reset_board()

    def reset_board(self):
        self.is_playing = False
        obs, info = self.env.reset(seed=int(time.time()))
        self.current_pos = 1
        self.step_count = 0
        self.total_reward = 0.0
        
        # Update BFS Info
        bfs = compute_bfs_baseline(self.board_size, self.cfg["ladders"], self.cfg["snakes"])
        self.lbl_bfs_moves.config(text=f"{bfs['min_moves']} rolls")
        path_str = str(bfs['path']) if len(str(bfs['path'])) < 26 else str(bfs['path'][:4]) + "..."
        self.lbl_bfs_path.config(text=path_str)

        self._update_stats(event_text="Board Reset")
        self.log_text.delete(1.0, tk.END)
        self.log_text.insert(tk.END, f"=== Reset to {self.cfg['description']} ===\n")
        self.draw_board()

    def _update_stats(self, event_text=""):
        self.lbl_square.config(text=f"{self.current_pos} / {self.board_size}")
        self.lbl_steps.config(text=str(self.step_count))
        self.lbl_reward.config(text=f"{self.total_reward:.1f}")
        if event_text:
            self.lbl_event.config(text=event_text)

    def draw_dice(self, val):
        self.dice_canvas.delete("all")
        # Draw white rounded square
        self.dice_canvas.create_rectangle(5, 5, 65, 65, fill="#ffffff", outline="#cbd5e0", width=2)
        # Pip positions (x, y)
        pips = {
            1: [(35, 35)],
            2: [(20, 20), (50, 50)],
            3: [(20, 20), (35, 35), (50, 50)],
            4: [(20, 20), (50, 20), (20, 50), (50, 50)],
            5: [(20, 20), (50, 20), (35, 35), (20, 50), (50, 50)],
            6: [(20, 18), (20, 35), (20, 52), (50, 18), (50, 35), (50, 52)]
        }
        r = 4.5
        for px, py in pips.get(val, [(35, 35)]):
            self.dice_canvas.create_oval(px - r, py - r, px + r, py + r, fill="#1a202c", outline="")

    def _get_square_coords(self, sq_num, w, h, cols, rows):
        """Computes square center and box coordinates in Boustrophedon (snake) order."""
        idx = sq_num - 1
        r = idx // cols
        c = idx % cols
        if r % 2 == 1:
            c = (cols - 1) - c  # reverse for odd rows
        grid_row = (rows - 1) - r  # row 0 at bottom
        
        pad_x = 20
        pad_y = 20
        cell_w = (w - 2 * pad_x) / cols
        cell_h = (h - 2 * pad_y) / rows
        
        x1 = pad_x + c * cell_w
        y1 = pad_y + grid_row * cell_h
        x2 = x1 + cell_w
        y2 = y1 + cell_h
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        return x1, y1, x2, y2, cx, cy

    def draw_board(self):
        self.canvas.delete("all")
        w = self.canvas.winfo_width()
        h = self.canvas.winfo_height()
        if w < 100 or h < 100:
            return

        # Determine grid dimensions
        if self.board_size == 30:
            cols, rows = 6, 5
        elif self.board_size == 50:
            cols, rows = 10, 5
        else:  # 100
            cols, rows = 10, 10

        # Draw squares
        self.square_centers = {}
        for sq in range(1, self.board_size + 1):
            x1, y1, x2, y2, cx, cy = self._get_square_coords(sq, w, h, cols, rows)
            self.square_centers[sq] = (cx, cy)
            
            # Checkerboard styling
            bg_col = "#242938" if (sq % 2 == 0) else "#2d3345"
            border_col = "#3a4157"
            
            if sq == 1:
                bg_col = "#1e3a5f"
            elif sq == self.board_size:
                bg_col = "#5a451e"
                
            self.canvas.create_rectangle(x1, y1, x2, y2, fill=bg_col, outline=border_col, width=1.5)
            
            # Number label
            lbl_text = f"{sq}"
            if sq == 1:
                lbl_text += " [START]"
            elif sq == self.board_size:
                lbl_text += " [GOAL 🏆]"
            self.canvas.create_text(x1 + 6, y1 + 6, anchor=tk.NW, text=lbl_text, font=("Segoe UI", 8, "bold"), fill="#718096" if sq not in [1, self.board_size] else "#f6e05e")

        # Draw Ladders (Bright Green with rungs)
        for base, top in self.cfg["ladders"].items():
            bx, by = self.square_centers[base]
            tx, ty = self.square_centers[top]
            # Ladder side rails
            offset = 6
            dx = -(ty - by)
            dy = (tx - bx)
            length = math.hypot(dx, dy)
            if length > 0:
                dx = (dx / length) * offset
                dy = (dy / length) * offset
            self.canvas.create_line(bx + dx, by + dy, tx + dx, ty + dy, fill="#48bb78", width=3)
            self.canvas.create_line(bx - dx, by - dy, tx - dx, ty - dy, fill="#48bb78", width=3)
            # Rungs
            for t in [0.2, 0.4, 0.6, 0.8]:
                rx1 = bx + dx + t * (tx - bx)
                ry1 = by + dy + t * (ty - by)
                rx2 = bx - dx + t * (tx - bx)
                ry2 = by - dy + t * (ty - by)
                self.canvas.create_line(rx1, ry1, rx2, ry2, fill="#68d391", width=2)
            # Ladder tag
            self.canvas.create_text(bx, by, text="🪜", font=("Segoe UI", 12))

        # Draw Snakes (Crimson wavy curves)
        for head, tail in self.cfg["snakes"].items():
            hx, hy = self.square_centers[head]
            tx, ty = self.square_centers[tail]
            mid_x = (hx + tx) / 2 + 15
            mid_y = (hy + ty) / 2
            self.canvas.create_line(hx, hy, mid_x, mid_y, tx, ty, fill="#f56565", width=4, smooth=True)
            # Snake Head
            self.canvas.create_oval(hx - 7, hy - 7, hx + 7, hy + 7, fill="#e53e3e", outline="#fff", width=1.5)
            self.canvas.create_text(hx, hy, text="🐍", font=("Segoe UI", 10))

        # Draw Agent Token
        if self.current_pos in self.square_centers:
            px, py = self.square_centers[self.current_pos]
            r = 13
            # Outer glow
            self.canvas.create_oval(px - r - 4, py - r - 4, px + r + 4, py + r + 4, fill="", outline="#63b3ed", width=2)
            # Player circle
            self.canvas.create_oval(px - r, py - r, px + r, py + r, fill="#3182ce", outline="#ffffff", width=2)
            self.canvas.create_text(px, py, text="🤖", font=("Segoe UI", 10))

    def step_manual(self):
        if self.current_pos >= self.board_size:
            messagebox.showinfo("Finished", "Goal already reached! Click Reset to play again.")
            return
        # Default manual step: pick greedy action towards ladder/goal
        action = self.env.action_space.sample()
        self._execute_step(action)

    def _execute_step(self, action):
        old_pos = self.current_pos
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.current_pos = self.env.current_pos
        self.step_count = self.env.step_count
        self.total_reward += reward
        
        dice_val = info["dice_roll"]
        event = info.get("event", "normal")
        self.draw_dice(dice_val)
        
        # Log to sidebar
        event_icon = "🪜" if event == "ladder" else "🐍" if event == "snake" else "🏆" if event == "goal" else "⛔" if event == "invalid_move" else "➡️"
        log_msg = f"Step {self.step_count:2d} | Dice {dice_val} | {event_icon} {event.upper()} | Sq {old_pos} -> {self.current_pos} | Rew: {reward:+.0f}\n"
        self.log_text.insert(tk.END, log_msg)
        self.log_text.see(tk.END)
        
        self._update_stats(event_text=f"{event.upper()} ({reward:+.0f})")
        self.draw_board()
        return terminated or truncated

    def play_random_policy(self):
        if self.is_playing:
            return
        self.reset_board()
        self.is_playing = True
        self._set_buttons_state(False)
        
        def run_loop():
            done = False
            while done is False and self.is_playing and self.current_pos < self.board_size:
                action = self.env.action_space.sample()
                done = self._execute_step(action)
                time.sleep(self.speed_ms / 1000.0)
            self.is_playing = False
            self._set_buttons_state(True)
            if self.current_pos == self.board_size:
                self.log_text.insert(tk.END, f"🎉 Random Agent finished in {self.step_count} moves!\n")
                
        threading.Thread(target=run_loop, daemon=True).start()

    def play_drl_policy(self):
        if self.is_playing:
            return
        self.reset_board()
        self.is_playing = True
        self._set_buttons_state(False)
        
        # Check or train agent
        if self.board_size not in self.trained_agents:
            self.log_text.insert(tk.END, "Training DRL Agent on this board (takes ~3s)...\n")
            self.root.update()
            agent = create_drl_agent("DQN", self.env, seed=42)
            agent.learn(total_timesteps=6000)
            self.trained_agents[self.board_size] = agent
            self.log_text.insert(tk.END, "Training Complete! Starting optimal rollout...\n")
            
        agent = self.trained_agents[self.board_size]
        
        def run_loop():
            done = False
            while done is False and self.is_playing and self.current_pos < self.board_size:
                obs = self.env._get_obs()
                action, _ = agent.predict(obs, deterministic=True)
                done = self._execute_step(int(action))
                time.sleep(self.speed_ms / 1000.0)
            self.is_playing = False
            self._set_buttons_state(True)
            if self.current_pos == self.board_size:
                self.log_text.insert(tk.END, f"🏆 Trained DRL Agent reached Goal in {self.step_count} moves! (BFS is {compute_bfs_baseline(self.board_size, self.cfg['ladders'], self.cfg['snakes'])['min_moves']})\n")

        threading.Thread(target=run_loop, daemon=True).start()

    def _set_buttons_state(self, enabled):
        state = tk.NORMAL if enabled else tk.DISABLED
        self.btn_random.config(state=state)
        self.btn_drl.config(state=state)
        self.btn_step.config(state=state)


def main():
    root = tk.Tk()
    app = SmartDiceBoardGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
