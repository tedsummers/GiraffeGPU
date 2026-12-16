#!/usr/bin/env python3
"""
GiraffeGPU Self-Play Training Data Generator
Generates self-play games with random opening plies (following Matthew Lai's Giraffe paper).
Records position FENs, move evaluations, search depths, and final game outcomes (TD-learning targets).
"""

import sys
import os
import time
import random
import subprocess
import json
import argparse
import shutil
import threading
import queue
from datetime import datetime

try:
    import chess
except ImportError:
    if os.path.exists("/usr/bin/python3") and os.path.realpath(sys.executable) != os.path.realpath("/usr/bin/python3"):
        os.execv("/usr/bin/python3", ["/usr/bin/python3"] + sys.argv)
    chess = None

def resolve_engine_path(p):
    if os.path.isabs(p): return p
    if os.path.exists(p): return os.path.abspath(p)
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cand = os.path.join(repo_dir, p)
    if os.path.exists(cand): return cand
    cand2 = os.path.join(repo_dir, os.path.basename(p))
    if os.path.exists(cand2): return cand2
    return os.path.abspath(p)

class UCIEngineInstance:
    def __init__(self, engine_path, device_id=-1, engine_options=None):
        self.engine_path = resolve_engine_path(engine_path)
        self.device_id = device_id
        self.engine_options = engine_options or {}
        self.process = subprocess.Popen(
            [self.engine_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1
        )
        self.send("uci")
        self.wait_for("uciok")
        for name, value in self.engine_options.items():
            self.send(f"setoption name {name} value {value}")
        if self.device_id >= 0:
            self.send(f"setoption name Device_GPU value {self.device_id}")
        self.send("isready")
        self.wait_for("readyok")

    def send(self, cmd):
        if self.process and self.process.stdin:
            self.process.stdin.write(cmd + "\n")
            self.process.stdin.flush()

    def wait_for(self, target, timeout=5.0):
        start = time.time()
        while time.time() - start < timeout:
            line = self.process.stdout.readline()
            if not line: break
            if target in line: return line
        return None

    def get_best_move(self, fen, movetime=100):
        self.send(f"position fen {fen}")
        self.send("isready")
        self.wait_for("readyok", timeout=3.0)
        self.send(f"go movetime {movetime}")

        best_move = None
        score_cp = 0
        depth = 0

        while True:
            line = self.process.stdout.readline()
            if not line: break
            line = line.strip()
            if line.startswith("info"):
                parts = line.split()
                for i, p in enumerate(parts):
                    if p == "depth" and i + 1 < len(parts):
                        try: depth = int(parts[i+1])
                        except: pass
                    elif p == "cp" and i + 1 < len(parts):
                        try: score_cp = int(parts[i+1])
                        except: pass
                    elif p == "mate" and i + 1 < len(parts):
                        try:
                            m_val = int(parts[i+1])
                            score_cp = 2000 if m_val > 0 else -2000
                        except: pass
            elif line.startswith("bestmove"):
                parts = line.split()
                if len(parts) >= 2:
                    best_move = parts[1]
                break

        return best_move, score_cp, depth

    def probe_depth(self, fen, target_depth=10):
        self.send(f"position fen {fen}")
        self.send(f"go depth {target_depth}")
        best_move = None
        score_cp = 0
        while True:
            line = self.process.stdout.readline()
            if not line:
                break
            line = line.strip()
            if line.startswith("info"):
                parts = line.split()
                for i, p in enumerate(parts):
                    if p == "cp" and i + 1 < len(parts):
                        try: score_cp = int(parts[i+1])
                        except: pass
                    elif p == "mate" and i + 1 < len(parts):
                        try:
                            m_val = int(parts[i+1])
                            score_cp = 2000 if m_val > 0 else -2000
                        except: pass
            elif line.startswith("bestmove"):
                parts = line.split()
                if len(parts) >= 2:
                    best_move = parts[1]
                break
        return best_move, score_cp

    def close(self):
        if self.process:
            try:
                self.send("quit")
                self.process.terminate()
            except: pass
            self.process = None

# Built-in lightweight move validator / generator using python-chess if available,
# or falling back to engine's own legal move responses.
def load_epd_fens(book_path):
    """Load 6-field starting FEN strings from an EPD or FEN opening book."""
    fens = []
    if not book_path or not os.path.exists(book_path):
        return fens
    with open(book_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 4:
                fen = f"{parts[0]} {parts[1]} {parts[2]} {parts[3]} 0 1"
                fens.append(fen)
    return fens

def get_random_opening(engine, plies=6, start_fen=None):
    """Create a legal, varied opening from startpos or an opening book FEN."""
    board = chess.Board(start_fen) if start_fen else chess.Board()
    moves = []
    for _ in range(max(0, plies)):
        legal = list(board.legal_moves)
        if not legal:
            break
        # Keep the first move sensible from startpos while allowing broad coverage.
        if not moves and start_fen is None:
            preferred = [m for m in legal if board.san(m) in ("e4", "d4", "Nf3", "c4")]
            move = random.choice(preferred or legal)
        else:
            move = random.choice(legal)
        moves.append(move.uci())
        board.push(move)
    return moves

def play_selfplay_game(engine_or_path, movetime=100, random_plies=6, max_moves=100,
                       engine_options=None, teacher_engine=None, teacher_depth=10,
                       book_fens=None):
    if chess is None:
        raise RuntimeError("python-chess is required for self-play dataset generation")
    owns_engine = isinstance(engine_or_path, str)
    engine = UCIEngineInstance(engine_or_path, engine_options=engine_options) if owns_engine else engine_or_path
    engine.send("ucinewgame")
    engine.send("isready")
    engine.wait_for("readyok")
    if teacher_engine is not None:
        teacher_engine.send("ucinewgame")
        teacher_engine.send("isready")
        teacher_engine.wait_for("readyok")

    start_fen = random.choice(book_fens) if book_fens else None
    moves_history = get_random_opening(engine, plies=random_plies, start_fen=start_fen)
    board = chess.Board(start_fen) if start_fen else chess.Board()
    for opening_move in moves_history:
        board.push_uci(opening_move)
    game_positions = []

    # Play out moves
    result = "1/2-1/2" # default draw
    res_val = 0.5
    adj_streak = 0

    for ply in range(len(moves_history), max_moves * 2):
        if board.is_game_over(claim_draw=True):
            outcome = board.outcome(claim_draw=True)
            if outcome and outcome.winner == chess.WHITE:
                result, res_val = "1-0", 1.0
            elif outcome and outcome.winner == chess.BLACK:
                result, res_val = "0-1", 0.0
            else:
                result, res_val = "1/2-1/2", 0.5
            break

        white_to_move = (board.turn == chess.WHITE)
        position_fen = board.fen()
        moves_str = " ".join(moves_history)
        if start_fen:
            pos_cmd = f"position fen {start_fen} moves {moves_str}" if moves_str else f"position fen {start_fen}"
        else:
            pos_cmd = f"position startpos moves {moves_str}" if moves_str else "position startpos"
        engine.send(pos_cmd)
        engine.send("isready")
        engine.wait_for("readyok")

        engine.send(f"go movetime {movetime}")
        best_move = None
        eval_score = 0
        depth = 0

        while True:
            line = engine.process.stdout.readline()
            if not line: break
            line = line.strip()
            if line.startswith("info"):
                parts = line.split()
                for i, p in enumerate(parts):
                    if p == "depth" and i + 1 < len(parts):
                        try: depth = int(parts[i+1])
                        except: pass
                    elif p == "cp" and i + 1 < len(parts):
                        try: eval_score = int(parts[i+1])
                        except: pass
                    elif p == "mate" and i + 1 < len(parts):
                        try:
                            m_val = int(parts[i+1])
                            eval_score = 2000 if m_val > 0 else -2000
                        except: pass
            elif line.startswith("bestmove"):
                parts = line.split()
                if len(parts) >= 2:
                    best_move = parts[1]
                break

        if not best_move or best_move == "0000" or best_move == "(none)":
            # Checkmate or stalemate
            if board.is_check():
                if white_to_move:
                    result, res_val = "0-1", 0.0
                else:
                    result, res_val = "1-0", 1.0
            else:
                result, res_val = "1/2-1/2", 0.5
            break

        teacher_bestmove = best_move
        recorded_eval = eval_score
        if teacher_engine is not None:
            t_move, t_cp = teacher_engine.probe_depth(position_fen, target_depth=teacher_depth)
            if t_move and t_move not in ("0000", "(none)"):
                teacher_bestmove = t_move
                recorded_eval = t_cp

        # Mark whether position is quiet (not in check, and best move is not a capture or promotion)
        is_quiet = not board.is_check()
        if is_quiet and teacher_bestmove:
            try:
                tm = chess.Move.from_uci(teacher_bestmove)
                if board.is_capture(tm) or tm.promotion is not None:
                    is_quiet = False
            except Exception:
                pass

        game_positions.append({
            "ply": ply,
            "fen": position_fen,
            "side": "W" if white_to_move else "B",
            "move": best_move,
            "bestmove": teacher_bestmove,
            "eval_cp": recorded_eval,
            "depth": depth,
            "is_quiet": is_quiet
        })

        moves_history.append(best_move)
        board.push_uci(best_move)

        # Adjudicate extreme evaluations using teacher eval when available,
        # requiring 4 consecutive decisive plies to prevent single-ply hallucinations.
        adj_white_cp = recorded_eval if white_to_move else -recorded_eval
        if adj_white_cp > 1000:
            adj_streak = adj_streak + 1 if adj_streak > 0 else 1
        elif adj_white_cp < -1000:
            adj_streak = adj_streak - 1 if adj_streak < 0 else -1
        else:
            adj_streak = 0

        if adj_streak >= 4:
            result, res_val = "1-0", 1.0
            break
        elif adj_streak <= -4:
            result, res_val = "0-1", 0.0
            break

    if owns_engine:
        engine.close()

    # Annotate positions with final outcome
    for pos in game_positions:
        pos["target_outcome"] = res_val if pos["side"] == "W" else (1.0 - res_val)

    return {
        "moves": moves_history,
        "plies": len(moves_history),
        "result": result,
        "positions": game_positions
    }

def main():
    parser = argparse.ArgumentParser(description="GiraffeGPU Self-Play Training Data Generator")
    parser.add_argument("--engine", default="./GiraffeGPU", help="Path to engine binary")
    parser.add_argument("--games", type=int, default=10, help="Number of games to generate")
    parser.add_argument("--movetime", type=int, default=100, help="Search movetime in ms (default: 100)")
    parser.add_argument("--output", default="testing/results/selfplay_dataset.jsonl", help="Output file (.jsonl)")
    parser.add_argument("--engine-options", default="", help="Comma-separated UCI options")
    parser.add_argument("--random-plies", type=int, default=6, help="Legal random opening plies (default: 6)")
    parser.add_argument("--max-moves", type=int, default=100, help="Maximum full moves per game")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducible openings")
    parser.add_argument("--workers", type=int, default=2, help="Parallel GPU self-play workers (default: 2 for Dual-GPU)")
    parser.add_argument("--teacher", default=None, help="Optional teacher engine binary (auto-detects stockfish if present)")
    parser.add_argument("--teacher-depth", type=int, default=10, help="Teacher distillation search depth (default: 10)")
    parser.add_argument("--book", default=None, help="Optional EPD/FEN opening book path for starting positions")
    parser.add_argument("--no-teacher", action="store_true", help="Disable teacher distillation during self-play")

    args = parser.parse_args()
    if args.seed is not None:
        random.seed(args.seed)

    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_path = args.output if os.path.isabs(args.output) else os.path.join(repo_dir, args.output)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    book_path = None
    if args.book:
        book_path = args.book if os.path.isabs(args.book) else os.path.join(repo_dir, args.book)
    book_fens = load_epd_fens(book_path)

    engine_options = {}
    for item in args.engine_options.split(","):
        if "=" in item:
            name, value = item.split("=", 1)
            engine_options[name.strip()] = value.strip()

    teacher_bin = None
    if not args.no_teacher:
        if args.teacher and os.path.exists(args.teacher):
            teacher_bin = args.teacher
        elif os.path.exists("/usr/local/bin/stockfish"):
            teacher_bin = "/usr/local/bin/stockfish"
        else:
            teacher_bin = shutil.which("stockfish")

    num_workers = max(1, min(args.workers, args.games))

    print(f"\n=======================================================")
    print(f"Starting Self-Play Generation: {args.games} games ({num_workers} GPU worker(s))")
    print(f"Engine:    {args.engine}")
    print(f"Teacher:   {f'{teacher_bin} (depth {args.teacher_depth})' if teacher_bin else 'None (Pure Self-Play)'}")
    if book_fens:
        print(f"Book:      {book_path} ({len(book_fens)} lines + {args.random_plies} random plies)")
    print(f"Movetime:  {args.movetime} ms per move")
    print(f"Output:    {output_path}")
    print(f"=======================================================\n")

    total_positions = 0
    t0 = time.time()

    if num_workers == 1:
        engine = UCIEngineInstance(args.engine, engine_options=engine_options)
        teacher = UCIEngineInstance(teacher_bin, engine_options={"Threads": "1", "Hash": "16"}) if teacher_bin else None
        try:
            with open(output_path, "a") as f_out:
                for g in range(1, args.games + 1):
                    g_start = time.time()
                    game_data = play_selfplay_game(engine, movetime=args.movetime,
                                                   random_plies=args.random_plies,
                                                   max_moves=args.max_moves,
                                                   engine_options=engine_options,
                                                   teacher_engine=teacher,
                                                   teacher_depth=args.teacher_depth,
                                                   book_fens=book_fens)
                    g_time = time.time() - g_start

                    for pos in game_data["positions"]:
                        record = {
                            "game_id": g,
                            "ply": pos["ply"],
                            "fen": pos["fen"],
                            "side": pos["side"],
                            "move": pos["move"],
                            "bestmove": pos.get("bestmove", pos["move"]),
                            "eval_cp": pos["eval_cp"],
                            "depth": pos["depth"],
                            "target_outcome": pos["target_outcome"],
                            "game_result": game_data["result"]
                        }
                        f_out.write(json.dumps(record) + "\n")
                        total_positions += 1

                    print(f"Game {g:>3}/{args.games}: {game_data['result']:<7} ({game_data['plies']} plies, {len(game_data['positions'])} positions, {g_time:.1f}s)")
        finally:
            engine.close()
            if teacher:
                teacher.close()
    else:
        game_queue = queue.Queue()
        for g in range(1, args.games + 1):
            game_queue.put(g)

        write_lock = threading.Lock()
        with open(output_path, "a") as f_out:
            def worker_fn(worker_idx):
                nonlocal total_positions
                worker_opts = dict(engine_options)
                if "Threads" not in worker_opts:
                    worker_opts["Threads"] = "2"
                engine = UCIEngineInstance(args.engine, device_id=worker_idx, engine_options=worker_opts)
                teacher = UCIEngineInstance(teacher_bin, engine_options={"Threads": "1", "Hash": "16"}) if teacher_bin else None
                try:
                    while True:
                        try:
                            g = game_queue.get_nowait()
                        except queue.Empty:
                            break
                        g_start = time.time()
                        game_data = play_selfplay_game(engine, movetime=args.movetime,
                                                       random_plies=args.random_plies,
                                                       max_moves=args.max_moves,
                                                       engine_options=worker_opts,
                                                       teacher_engine=teacher,
                                                       teacher_depth=args.teacher_depth,
                                                       book_fens=book_fens)
                        g_time = time.time() - g_start
                        with write_lock:
                            for pos in game_data["positions"]:
                                record = {
                                    "game_id": g,
                                    "ply": pos["ply"],
                                    "fen": pos["fen"],
                                    "side": pos["side"],
                                    "move": pos["move"],
                                    "bestmove": pos.get("bestmove", pos["move"]),
                                    "eval_cp": pos["eval_cp"],
                                    "depth": pos["depth"],
                                    "target_outcome": pos["target_outcome"],
                                    "game_result": game_data["result"]
                                }
                                f_out.write(json.dumps(record) + "\n")
                                total_positions += 1
                            f_out.flush()
                            print(f"[GPU {worker_idx}] Game {g:>3}/{args.games}: {game_data['result']:<7} ({game_data['plies']} plies, {len(game_data['positions'])} positions, {g_time:.1f}s)")
                finally:
                    engine.close()
                    if teacher:
                        teacher.close()

            threads = [threading.Thread(target=worker_fn, args=(w,)) for w in range(num_workers)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

    total_elapsed = time.time() - t0
    print("\n" + "=" * 55)
    print(f"Self-play generation completed in {total_elapsed:.1f}s")
    print(f"Total training samples recorded: {total_positions}")
    print(f"Saved to: {args.output}")
    print("=" * 55 + "\n")

if __name__ == "__main__":
    main()
