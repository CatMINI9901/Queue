import queue
import random
import threading
import time
import tkinter as tk
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

H, W = 10, 6

BASE_PIECES: Dict[str, List[Tuple[int, int]]] = {
    "F": [(0, 1), (1, 0), (1, 1), (1, 2), (2, 2)],
    "I": [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)],
    "L": [(0, 0), (1, 0), (2, 0), (3, 0), (3, 1)],
    "N": [(0, 1), (1, 1), (2, 1), (2, 0), (3, 0)],
    "P": [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0)],
    "T": [(0, 0), (0, 1), (0, 2), (1, 1), (2, 1)],
    "U": [(0, 0), (0, 2), (1, 0), (1, 1), (1, 2)],
    "V": [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2)],
    "W": [(0, 0), (1, 0), (1, 1), (2, 1), (2, 2)],
    "X": [(0, 1), (1, 0), (1, 1), (1, 2), (2, 1)],
    "Y": [(0, 1), (1, 0), (1, 1), (2, 1), (3, 1)],
    "Z": [(0, 0), (0, 1), (1, 1), (2, 1), (2, 2)],
}

PIECE_NAMES = list(BASE_PIECES.keys())
PIECE_COLORS = [
    "#e06c75", "#61afef", "#98c379", "#e5c07b",
    "#c678dd", "#56b6c2", "#d19a66", "#ff79c6",
    "#7fd962", "#73d0ff", "#ffa759", "#b39ddb",
]


def normalize_shape(coords: List[Tuple[int, int]]) -> Tuple[Tuple[int, int], ...]:
    min_y = min(y for y, _ in coords)
    min_x = min(x for _, x in coords)
    return tuple(sorted((y - min_y, x - min_x) for y, x in coords))


def generate_orientations(coords: List[Tuple[int, int]]) -> List[Tuple[Tuple[int, int], ...]]:
    seen = set()
    result = []
    for flip in range(2):
        pts = [(-y, x) if flip else (y, x) for y, x in coords]
        for _ in range(4):
            pts = [(x, -y) for y, x in pts]
            norm = normalize_shape(pts)
            if norm not in seen:
                seen.add(norm)
                result.append(norm)
    return result


ORIENTATIONS: List[List[Tuple[int, int]]] = [
    generate_orientations(BASE_PIECES[name]) for name in PIECE_NAMES
]


def canonical_board_key(board: np.ndarray) -> bytes:
    """10x6の対称変換（恒等・上下反転・左右反転・180度回転）で代表キーを作る。"""
    transforms = [
        board,
        board[::-1, :],
        board[:, ::-1],
        board[::-1, ::-1],
    ]
    return min(t.tobytes() for t in transforms)


def find_first_empty(board: np.ndarray) -> Optional[Tuple[int, int]]:
    for y in range(H):
        for x in range(W):
            if board[y, x] == -1:
                return y, x
    return None


def can_place(board: np.ndarray, ori: Tuple[Tuple[int, int], ...], ay: int, ax: int) -> bool:
    for dy, dx in ori:
        ny, nx = ay + dy, ax + dx
        if not (0 <= ny < H and 0 <= nx < W) or board[ny, nx] != -1:
            return False
    return True


def collect_trajectories(num_solutions: int = 40, seed: int = 123):
    rng = random.Random(seed)
    trajectories = []
    seen_keys: Set[bytes] = set()
    board = np.full((H, W), -1, dtype=np.int8)
    used = [False] * len(PIECE_NAMES)
    history = []
    sol_count = 0

    def dfs(placed_count: int):
        nonlocal sol_count
        if sol_count >= num_solutions:
            return
        if placed_count == len(PIECE_NAMES):
            key = canonical_board_key(board)
            if key not in seen_keys:
                seen_keys.add(key)
                trajectories.extend(history)
                sol_count += 1
            return
        empty = find_first_empty(board)
        if empty is None:
            return
        ey, ex = empty
        candidates = []
        for pid in range(len(PIECE_NAMES)):
            if used[pid]:
                continue
            for ori in ORIENTATIONS[pid]:
                for dy, dx in ori:
                    ay, ax = ey - dy, ex - dx
                    if can_place(board, ori, ay, ax):
                        candidates.append((pid, ori, ay, ax))
        rng.shuffle(candidates)
        for pid, ori, ay, ax in candidates:
            label = pid * (H * W) + ay * W + ax
            history.append((board.copy(), used.copy(), label))
            used[pid] = True
            for dy, dx in ori:
                board[ay + dy, ax + dx] = pid
            dfs(placed_count + 1)
            for dy, dx in ori:
                board[ay + dy, ax + dx] = -1
            used[pid] = False
            history.pop()
            if sol_count >= num_solutions:
                return

    dfs(0)
    return trajectories


def board_to_tensor(board: np.ndarray, used: List[bool]) -> np.ndarray:
    empty = (board == -1).astype(np.float32)[None, :, :]
    occupied = (board != -1).astype(np.float32)[None, :, :]
    rem = np.zeros((len(PIECE_NAMES), H, W), dtype=np.float32)
    for pid, is_used in enumerate(used):
        if not is_used:
            rem[pid, :, :] = 1.0
    return np.concatenate([empty, occupied, rem], axis=0)


class TinyPolicyCNN(nn.Module):
    def __init__(self, num_classes: int = len(PIECE_NAMES) * H * W):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(14, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * H * W, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def overlap_penalty(board: np.ndarray, ori, ay: int, ax: int, pid: int, prev_boards: List[np.ndarray]) -> float:
    """既出解と『同じピースが同じ位置』になるほど減点して別ルートを促す。"""
    if not prev_boards:
        return 0.0
    pen = 0.0
    for pb in prev_boards[-8:]:
        same = 0
        for dy, dx in ori:
            if pb[ay + dy, ax + dx] == pid:
                same += 1
        pen += same * 0.35
    return pen


def solve_diverse_batch(
    model: Optional[nn.Module],
    device: torch.device,
    target_new: int = 8,
    temperature: float = 1.4,
    max_nodes_per_try: int = 12000,
    max_attempts: int = 40,
    existing_keys: Optional[Set[bytes]] = None,
    existing_boards: Optional[List[np.ndarray]] = None,
    stop_flag: Optional[threading.Event] = None,
):
    seen_keys = set(existing_keys) if existing_keys else set()
    known_boards = list(existing_boards) if existing_boards else []
    found_boards: List[np.ndarray] = []
    last_frames: List[np.ndarray] = [np.full((H, W), -1, dtype=np.int8)]
    total_nodes = 0
    t0 = time.perf_counter()

    for attempt in range(max_attempts):
        if stop_flag and stop_flag.is_set():
            break
        if len(found_boards) >= target_new:
            break

        rng = random.Random(1000 + attempt * 97 + len(seen_keys))
        board = np.full((H, W), -1, dtype=np.int8)
        used = [False] * len(PIECE_NAMES)
        nodes = 0
        best_board = board.copy()
        best_placed = 0
        frames: List[np.ndarray] = [board.copy()]

        def order_candidates(candidates, placed_count: int):
            if not candidates:
                return candidates
            if model is not None and placed_count < 7:
                with torch.no_grad():
                    x = torch.from_numpy(board_to_tensor(board, used)[None]).to(device)
                    logits = model(x)[0].cpu().numpy()
                scores = []
                for pid, ori, ay, ax in candidates:
                    lbl = pid * (H * W) + ay * W + ax
                    s = float(logits[lbl]) - overlap_penalty(board, ori, ay, ax, pid, known_boards)
                    scores.append(s)
                t = max(0.2, temperature)
                arr = np.array(scores, dtype=np.float64) / t
                arr -= arr.max()
                probs = np.exp(arr)
                probs /= probs.sum()
                order = rng.choices(range(len(candidates)), weights=probs.tolist(), k=len(candidates))
                used_idx = set()
                ordered = []
                for idx in order:
                    if idx not in used_idx:
                        used_idx.add(idx)
                        ordered.append(candidates[idx])
                for idx in range(len(candidates)):
                    if idx not in used_idx:
                        ordered.append(candidates[idx])
                return ordered

            # 中盤以降やDFS時は既出解との被りを避けつつシャッフル
            scored = [
                (overlap_penalty(board, ori, ay, ax, pid, known_boards) + rng.random() * 0.6, pid, ori, ay, ax)
                for pid, ori, ay, ax in candidates
            ]
            scored.sort(key=lambda item: item[0])
            return [(pid, ori, ay, ax) for _, pid, ori, ay, ax in scored]

        def dfs(placed_count: int) -> Optional[np.ndarray]:
            nonlocal nodes, best_board, best_placed
            if stop_flag and stop_flag.is_set():
                return None
            if nodes >= max_nodes_per_try:
                return None
            if placed_count > best_placed:
                best_placed = placed_count
                best_board = board.copy()
            if placed_count == len(PIECE_NAMES):
                frames.append(board.copy())
                return board.copy()

            empty = find_first_empty(board)
            if empty is None:
                return None
            ey, ex = empty

            candidates = []
            for pid in range(len(PIECE_NAMES)):
                if used[pid]:
                    continue
                for ori in ORIENTATIONS[pid]:
                    for dy, dx in ori:
                        ay, ax = ey - dy, ex - dx
                        if can_place(board, ori, ay, ax):
                            candidates.append((pid, ori, ay, ax))

            candidates = order_candidates(candidates, placed_count)
            for pid, ori, ay, ax in candidates:
                nodes += 1
                if nodes % 200 == 0:
                    frames.append(board.copy())
                if nodes >= max_nodes_per_try or (stop_flag and stop_flag.is_set()):
                    return None
                used[pid] = True
                for dy, dx in ori:
                    board[ay + dy, ax + dx] = pid
                sol = dfs(placed_count + 1)
                if sol is not None:
                    return sol
                for dy, dx in ori:
                    board[ay + dy, ax + dx] = -1
                used[pid] = False
            return None

        sol = dfs(0)
        total_nodes += nodes
        last_frames = frames if sol is None else [sol.copy()]
        if sol is not None:
            key = canonical_board_key(sol)
            if key not in seen_keys:
                seen_keys.add(key)
                known_boards.append(sol.copy())
                found_boards.append(sol.copy())

    dt = time.perf_counter() - t0
    return found_boards, seen_keys, last_frames, total_nodes, dt


class PentominoGUI:
    CELL = 52

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("10×6 ペントミノAI 実験室（多様解コレクター）")
        self.root.configure(bg="#0b132b")

        self.trajectories = []
        self.model: Optional[nn.Module] = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.msg_queue: queue.Queue = queue.Queue()
        self.stop_event = threading.Event()

        self.solutions: List[np.ndarray] = []
        self.seen_keys: Set[bytes] = set()
        self.sol_idx = -1

        self.frames: List[np.ndarray] = [np.full((H, W), -1, dtype=np.int8)]
        self.frame_idx = 0
        self.playing = False
        self.play_job = None

        self._build_ui()
        self.draw_board(self.frames[0])
        self.root.after(80, self._poll_queue)

    def _build_ui(self):
        top = tk.Frame(self.root, bg="#0b132b", padx=10, pady=8)
        top.pack(fill=tk.X)

        btn_cfg = {
            "bg": "#1c2541",
            "fg": "#f0f4f8",
            "activebackground": "#3a506b",
            "relief": tk.FLAT,
            "padx": 8,
            "pady": 5,
        }
        tk.Button(top, text="1. データ収集", command=self.on_collect, **btn_cfg).pack(side=tk.LEFT, padx=2)
        tk.Button(top, text="2. BC学習", command=self.on_train, **btn_cfg).pack(side=tk.LEFT, padx=2)
        tk.Button(top, text="3. DFS多様解", command=lambda: self.on_collect_diverse(False), **btn_cfg).pack(side=tk.LEFT, padx=2)
        tk.Button(top, text="4. AI多様解", command=lambda: self.on_collect_diverse(True), **btn_cfg).pack(side=tk.LEFT, padx=2)
        tk.Button(top, text="停止", command=self.on_stop, bg="#7f1d1d", fg="#fff", relief=tk.FLAT, padx=8, pady=5).pack(side=tk.LEFT, padx=6)

        self.canvas = tk.Canvas(
            self.root,
            width=W * self.CELL,
            height=H * self.CELL,
            bg="#060b19",
            highlightthickness=2,
            highlightbackground="#3a506b",
        )
        self.canvas.pack(padx=10, pady=4)

        stock = tk.Frame(self.root, bg="#0b132b", padx=10, pady=4)
        stock.pack(fill=tk.X)
        tk.Button(stock, text="← 前の解", command=self.prev_solution, **btn_cfg).pack(side=tk.LEFT, padx=2)
        tk.Button(stock, text="次の解 →", command=self.next_solution, **btn_cfg).pack(side=tk.LEFT, padx=2)
        self.sol_label = tk.Label(stock, text="解ストック: 0件", bg="#0b132b", fg="#93c5fd")
        self.sol_label.pack(side=tk.LEFT, padx=10)

        ctrl = tk.Frame(self.root, bg="#0b132b", padx=10, pady=4)
        ctrl.pack(fill=tk.X)
        self.play_btn = tk.Button(ctrl, text="再生", command=self.toggle_play, **btn_cfg)
        self.play_btn.pack(side=tk.LEFT)

        tk.Label(ctrl, text="温度T:", bg="#0b132b", fg="#cbd5e1").pack(side=tk.LEFT, padx=(10, 2))
        self.temp_scale = tk.Scale(ctrl, from_=0.4, to=3.0, resolution=0.1, orient=tk.HORIZONTAL, bg="#0b132b", fg="#cbd5e1", highlightthickness=0, length=100)
        self.temp_scale.set(1.4)
        self.temp_scale.pack(side=tk.LEFT)

        tk.Label(ctrl, text="速度(ms):", bg="#0b132b", fg="#cbd5e1").pack(side=tk.LEFT, padx=(8, 2))
        self.speed_scale = tk.Scale(ctrl, from_=20, to=400, orient=tk.HORIZONTAL, bg="#0b132b", fg="#cbd5e1", highlightthickness=0, length=100)
        self.speed_scale.set(80)
        self.speed_scale.pack(side=tk.LEFT)

        self.frame_label = tk.Label(ctrl, text="Frame 1/1", bg="#0b132b", fg="#94a3b8")
        self.frame_label.pack(side=tk.RIGHT)

        self.status_var = tk.StringVar(value=f"Device: {self.device} | 10×6 モード準備OK")
        tk.Label(self.root, textvariable=self.status_var, bg="#111d3a", fg="#e2e8f0", anchor="w", padx=10, pady=6).pack(fill=tk.X, padx=10, pady=(4, 10))

    def draw_board(self, board: np.ndarray):
        self.canvas.delete("all")
        c = self.CELL
        for y in range(H):
            for x in range(W):
                pid = int(board[y, x])
                x0, y0 = x * c, y * c
                x1, y1 = x0 + c, y0 + c
                fill = "#111b33" if pid < 0 else PIECE_COLORS[pid % len(PIECE_COLORS)]
                self.canvas.create_rectangle(x0, y0, x1, y1, fill=fill, outline="#263859", width=1)
                if pid >= 0:
                    self.canvas.create_text((x0 + x1) / 2, (y0 + y1) / 2, text=PIECE_NAMES[pid], fill="#060b19", font=("Consolas", 14, "bold"))
        self.frame_label.config(text=f"Frame {self.frame_idx + 1}/{len(self.frames)}")
        if self.solutions and 0 <= self.sol_idx < len(self.solutions):
            self.sol_label.config(text=f"解ストック: {self.sol_idx + 1}/{len(self.solutions)}件")
        else:
            self.sol_label.config(text="解ストック: 0件")

    def prev_solution(self):
        if not self.solutions:
            return
        self.playing = False
        self.play_btn.config(text="再生")
        self.sol_idx = (self.sol_idx - 1) % len(self.solutions)
        self.frames = [self.solutions[self.sol_idx].copy()]
        self.frame_idx = 0
        self.draw_board(self.frames[0])

    def next_solution(self):
        if not self.solutions:
            return
        self.playing = False
        self.play_btn.config(text="再生")
        self.sol_idx = (self.sol_idx + 1) % len(self.solutions)
        self.frames = [self.solutions[self.sol_idx].copy()]
        self.frame_idx = 0
        self.draw_board(self.frames[0])

    def _run_bg(self, fn):
        self.stop_event.clear()
        threading.Thread(target=fn, daemon=True).start()

    def on_collect(self):
        self.status_var.set("10×6 解軌道を収集中...")
        def work():
            traj = collect_trajectories(num_solutions=40, seed=123)
            self.msg_queue.put(("collected", traj))
        self._run_bg(work)

    def on_train(self):
        if not self.trajectories:
            self.status_var.set("先に「1. データ収集」をやってね")
            return
        self.status_var.set("CNN模倣学習中...")
        def work():
            model = TinyPolicyCNN().to(self.device)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
            X = np.stack([board_to_tensor(b, u) for b, u, _ in self.trajectories])
            Y = np.array([lbl for _, _, lbl in self.trajectories], dtype=np.int64)
            n = len(X)
            last_loss = 0.0
            for ep in range(1, 7):
                idx = np.random.permutation(n)
                tot = 0.0
                for i in range(0, n, 128):
                    b_idx = idx[i : i + 128]
                    xb = torch.from_numpy(X[b_idx]).to(self.device)
                    yb = torch.from_numpy(Y[b_idx]).to(self.device)
                    loss = F.cross_entropy(model(xb), yb)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    tot += loss.item() * len(b_idx)
                last_loss = tot / n
                self.msg_queue.put(("status", f"BC学習 epoch {ep}/6 loss={last_loss:.4f}"))
            self.msg_queue.put(("trained", (model, last_loss)))
        self._run_bg(work)

    def on_collect_diverse(self, use_ai: bool):
        if use_ai and self.model is None:
            self.status_var.set("先に「2. BC学習」をやってね")
            return
        temp = float(self.temp_scale.get())
        mode = "AI多様解" if use_ai else "DFS多様解"
        self.status_var.set(f"{mode} 収集中 (T={temp:.1f})...")
        def work():
            found, keys, frames, nodes, dt = solve_diverse_batch(
                model=self.model if use_ai else None,
                device=self.device,
                target_new=8,
                temperature=temp,
                max_nodes_per_try=12000,
                max_attempts=40,
                existing_keys=self.seen_keys,
                existing_boards=self.solutions,
                stop_flag=self.stop_event,
            )
            self.msg_queue.put(("diverse", (mode, found, keys, frames, nodes, dt)))
        self._run_bg(work)

    def on_stop(self):
        self.stop_event.set()
        self.playing = False
        self.play_btn.config(text="再生")
        self.status_var.set("停止要求を出したよ")

    def toggle_play(self):
        self.playing = not self.playing
        self.play_btn.config(text="一時停止" if self.playing else "再生")
        if self.playing:
            self._step_play()

    def _step_play(self):
        if not self.playing:
            return
        self.frame_idx = (self.frame_idx + 1) % len(self.frames)
        self.draw_board(self.frames[self.frame_idx])
        delay = int(self.speed_scale.get())
        self.play_job = self.root.after(delay, self._step_play)

    def _poll_queue(self):
        while not self.msg_queue.empty():
            kind, payload = self.msg_queue.get_nowait()
            if kind == "status":
                self.status_var.set(payload)
            elif kind == "collected":
                self.trajectories = payload
                self.status_var.set(f"収集完了: {len(payload)} ステップ")
            elif kind == "trained":
                model, loss = payload
                self.model = model
                self.status_var.set(f"BC学習完了 (final loss={loss:.4f})")
            elif kind == "diverse":
                mode, found, keys, frames, nodes, dt = payload
                self.seen_keys = keys
                if found:
                    self.solutions.extend(found)
                    self.sol_idx = len(self.solutions) - 1
                    self.frames = [self.solutions[self.sol_idx].copy()]
                else:
                    self.frames = frames
                self.frame_idx = 0
                self.draw_board(self.frames[0])
                self.status_var.set(f"{mode}: 新規+{len(found)}件 (累計{len(self.solutions)}件) | nodes={nodes} | {dt:.2f}s")
        self.root.after(80, self._poll_queue)


if __name__ == "__main__":
    root = tk.Tk()
    PentominoGUI(root)
    root.mainloop()
