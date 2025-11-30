"""Agent implementations for Close The Box, including MCTS and MDP Value Iteration policies, as well as other simple policies."""

from __future__ import annotations
import functools
import itertools
import random
from typing import List
import pickle
import os
import math
from closethebox import CloseTheBox

# --- Persistent MCTS Policy ---
MCTS_POLICY_FILE = "mcts_policy.pkl"


# --- MDP Value Iteration Policy ---
def all_possible_rolls(boxes):
    highest = max(boxes) if boxes else 0
    if highest <= 6:
        # One die
        return [(i, 1, 1 / 6) for i in range(1, 7)]
    else:
        # Two dice, with probabilities
        probs = {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1}
        total = 36
        return [(i, 2, probs[i] / total) for i in range(2, 13)]


@functools.lru_cache(maxsize=None)
def mdp_value(boxes_tuple):
    boxes = list(boxes_tuple)
    if not boxes:
        return 0.0
    min_expected = float("inf")
    for total, dice_count, prob in all_possible_rolls(boxes):
        combos = []
        for r in range(1, len(boxes) + 1):
            for combo in itertools.combinations(boxes, r):
                if sum(combo) == total:
                    combos.append(combo)
        if not combos:
            # No move possible for this roll
            expected = sum(boxes)
        else:
            # Choose the move that minimizes expected value after move
            best = float("inf")
            for combo in combos:
                next_boxes = tuple(sorted([b for b in boxes if b not in combo]))
                val = mdp_value(next_boxes)
                if val < best:
                    best = val
            expected = best
        min_expected = (
            min(min_expected, expected) if min_expected != float("inf") else expected
        )
    return min_expected


def mdp_policy(game, total, combos):
    boxes = tuple(sorted(game.open_boxes))
    # For the current roll, pick the move that minimizes expected value
    best = None
    best_val = float("inf")
    for combo in combos:
        next_boxes = tuple(sorted([b for b in game.open_boxes if b not in combo]))
        val = mdp_value(next_boxes)
        if val < best_val:
            best_val = val
            best = combo
    if best is not None:
        return list(best)
    return random.choice(combos)


# --- MCTS Implementation ---
class MCTSNode:
    """Node in the MCTS tree."""

    def __init__(self, state: List[int], player_turn: bool = True):
        self.state = list(state)  # open boxes
        self.children = dict()  # move: MCTSNode
        self.visits = 0
        self.total_score = 0.0
        self.player_turn = player_turn

    def is_terminal(self) -> bool:
        return len(self.state) == 0

    def expand(self, total: int, combos: List[List[int]]):
        """Expand this node by creating children for all legal moves."""
        for combo in combos:
            move = tuple(combo)
            if move not in self.children:
                next_state = [x for x in self.state if x not in combo]
                self.children[move] = MCTSNode(next_state, player_turn=True)

    def best_child(self, c_param=1.4):
        # UCB1
        best_score = -float("inf")
        best_move = None
        for move, child in self.children.items():
            if child.visits == 0:
                ucb = float("inf")
            else:
                ucb = -child.total_score / child.visits + c_param * math.sqrt(
                    2 * math.log(self.visits) / child.visits
                )
            if ucb > best_score:
                best_score = ucb
                best_move = move
        return best_move, self.children[best_move] if best_move else (None, None)


def mcts_train_and_save(n_games=10000, n_sim=200, filename=MCTS_POLICY_FILE):
    """Train MCTS on n_games and save state->move stats to file."""
    stats = {}  # key: tuple(open_boxes), value: {move: [total_score, visits]}

    for i in range(n_games):
        # Progress bar
        progress = (i + 1) / n_games * 100
        bar_length = 40
        filled = int(bar_length * (i + 1) / n_games)
        bar = "=" * filled + "-" * (bar_length - filled)
        print(
            f"\rTraining: [{bar}] {progress:.1f}% ({i + 1}/{n_games})",
            end="",
            flush=True,
        )

        game = CloseTheBox()
        while True:
            state = tuple(sorted(game.open_boxes))

            if not game.open_boxes:
                break

            highest = max(game.open_boxes)
            dice_count = 1 if highest <= 6 else 2
            total = sum(random.randint(1, 6) for _ in range(dice_count))
            combos = game.legal_combinations(total)

            if not combos:
                break

            # MCTS for this state
            root = MCTSNode(game.open_boxes)
            root.expand(total, combos)

            for _ in range(n_sim):
                node = root
                boxes = list(game.open_boxes)
                # UCT selection for this move
                if not node.children:
                    continue
                # UCB1: select child maximizing -avg_score + c * sqrt(2*log(N)/n)
                c_param = 1.4
                best_score = -float("inf")
                best_move = None
                for move, child in node.children.items():
                    if child.visits == 0:
                        ucb = float("inf")
                    else:
                        ucb = -child.total_score / child.visits + c_param * math.sqrt(
                            2 * math.log(node.visits + 1) / child.visits
                        )
                    if ucb > best_score:
                        best_score = ucb
                        best_move = move
                if best_move is None:
                    move = random.choice(list(node.children.keys()))
                else:
                    move = best_move
                node = node.children[move]
                boxes = [x for x in boxes if x not in move]
                score = mcts_simulate_playout(boxes)
                node.visits += 1
                node.total_score += score
                root.visits += 1
                root.total_score += score
            # Record stats for this state
            if state not in stats:
                stats[state] = {}
            for move, child in root.children.items():
                if move not in stats[state]:
                    stats[state][move] = [0.0, 0]
                stats[state][move][0] += child.total_score
                stats[state][move][1] += child.visits
            # Choose best move for this state, but only among valid combos for this roll
            valid_moves = [tuple(sorted(c)) for c in combos]
            best_avg = float("inf")
            best_move = None

            for move, (total_score, visits) in stats[state].items():
                if move in valid_moves and visits > 0:
                    avg = total_score / visits
                    if avg < best_avg:
                        best_avg = avg
                        best_move = move

            if best_move is None:
                # fallback: pick a random valid move for this roll
                best_move = random.choice(valid_moves)
            # Exploration: 25% chance to ignore best move and explore
            if random.random() < 0.25:
                # Explore: choose random valid move
                best_move = random.choice(valid_moves)

            game.apply_move(list(best_move))
    print()  # New line after progress bar
    # Save stats
    with open(filename, "wb") as f:
        pickle.dump(stats, f)
    print(f"MCTS training complete. Policy saved to {filename}")
    return stats


def mcts_load_policy(filename=MCTS_POLICY_FILE):
    with open(filename, "rb") as f:
        stats = pickle.load(f)
    print(f"Loaded MCTS policy from {filename}")
    return stats


def mcts_policy_saved(
    game: CloseTheBox, total: int, combos: List[List[int]], stats
) -> List[int]:
    state = tuple(sorted(game.open_boxes))
    if state in stats:
        # Only consider moves valid for this roll
        valid_moves = [tuple(sorted(c)) for c in combos]
        best_avg = float("inf")
        best_move = None
        for move, (total_score, visits) in stats[state].items():
            if move in valid_moves and visits > 0:
                avg = total_score / visits
                if avg < best_avg:
                    best_avg = avg
                    best_move = move
        if best_move is not None:
            return list(best_move)
    # Fallback: random legal move
    return random.choice(combos)


def mcts_simulate_playout(boxes: List[int]) -> int:
    """Simulate a random game from this state, return final score."""
    open_boxes = list(boxes)
    while open_boxes:
        highest = max(open_boxes)
        dice_count = 1 if highest <= 6 else 2
        total = sum(random.randint(1, 6) for _ in range(dice_count))
        # Find all combos
        combos = []
        for r in range(1, len(open_boxes) + 1):
            for combo in itertools.combinations(open_boxes, r):
                if sum(combo) == total:
                    combos.append(list(combo))
        if not combos:
            break
        # Randomly pick a combo
        chosen = random.choice(combos)
        for n in chosen:
            open_boxes.remove(n)
    return sum(open_boxes)


# --- Policy functions ---
def close_largest_policy(game, total, combos):
    # Choose the combo that closes the largest single box (break ties randomly)
    max_box = -1
    best = []
    for combo in combos:
        largest = max(combo)
        if largest > max_box:
            max_box = largest
            best = [combo]
        elif largest == max_box:
            best.append(combo)
    return random.choice(best)


def close_most_policy(game, total, combos):
    # Choose the combo that closes the most boxes (break ties randomly)
    max_len = max(len(c) for c in combos)
    best = [c for c in combos if len(c) == max_len]
    return random.choice(best)


def run_trials(policy_fn, n_trials=1000, seed=42, verbose=False, mcts_sim=None):
    # Run n_trials games using the given policy function, return average final score
    scores = []
    random.seed(seed)
    for i in range(n_trials):
        game = CloseTheBox()
        policy = policy_fn
        final, _ = game.simulate(seed=None, verbose=verbose, policy=policy)
        scores.append(final)
    avg = sum(scores) / len(scores)
    return avg, scores


def main():
    seed = 42
    n_trials = 1000
    mcts_train_games = 10000
    mcts_sim = 200

    # Train or load MCTS policy
    if not os.path.exists(MCTS_POLICY_FILE):
        print(
            f"Training MCTS policy on {mcts_train_games} games (this may take a while)..."
        )
        stats = mcts_train_and_save(
            n_games=mcts_train_games, n_sim=mcts_sim, filename=MCTS_POLICY_FILE
        )
    else:
        stats = mcts_load_policy(MCTS_POLICY_FILE)

    # Evaluate saved MCTS policy
    def policy_fn(game, total, combos):
        return mcts_policy_saved(game, total, combos, stats)

    avg_mcts, _ = run_trials(policy_fn, n_trials=n_trials, seed=seed)
    print(f"Saved MCTS policy: avg final score = {avg_mcts:.2f}")

    # Evaluate MDP policy
    avg_mdp, _ = run_trials(mdp_policy, n_trials=1000, seed=seed)
    print(f"MDP policy: avg final score = {avg_mdp:.2f}")

    # Optionally, also show other simple policies for comparison
    avg_largest, _ = run_trials(close_largest_policy, n_trials=n_trials, seed=seed)
    print(f"Close-largest policy: avg final score = {avg_largest:.2f}")
    avg_most, _ = run_trials(close_most_policy, n_trials=n_trials, seed=seed)
    print(f"Close-most policy: avg final score = {avg_most:.2f}")


if __name__ == "__main__":
    main()
