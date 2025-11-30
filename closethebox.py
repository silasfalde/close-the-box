from typing import List, Tuple
import random
import itertools


class CloseTheBox:
    def __init__(self) -> None:
        self.open_boxes: List[int] = list(range(1, 10))

    def highest_open(self) -> int:
        return max(self.open_boxes) if self.open_boxes else 0

    def roll(self) -> Tuple[int, int]:
        """Roll either one or two dice and return (total, dice_count)."""
        dice_count = 1 if self.highest_open() <= 6 else 2
        total = sum(random.randint(1, 6) for _ in range(dice_count))
        return total, dice_count

    def all_possible_rolls(self) -> List[Tuple[int, int]]:
        """Return all possible (total, dice_count) pairs for the current state."""
        dice_count = 1 if self.highest_open() <= 6 else 2
        if dice_count == 1:
            return [(i, 1) for i in range(1, 7)]
        else:
            # All possible sums for two dice (2-12), with their probabilities
            return [(i, 2) for i in range(2, 13)]

    def legal_combinations(self, total: int) -> List[List[int]]:
        """Return all combinations of open boxes that sum to `total`."""
        combos: List[List[int]] = []
        boxes = sorted(self.open_boxes)
        for r in range(1, len(boxes) + 1):
            for combo in itertools.combinations(boxes, r):
                if sum(combo) == total:
                    combos.append(list(combo))
        return combos

    def apply_move(self, combo: List[int]) -> None:
        for n in combo:
            if n in self.open_boxes:
                self.open_boxes.remove(n)

    def score(self) -> int:
        return sum(self.open_boxes)

    def is_finished(self) -> bool:
        if not self.open_boxes:
            return True
        # Check if any move exists for any possible roll (1-12),
        # but faster is to test the next roll only — in gameplay we check per roll.
        return False

    def simulate(
        self, seed: int | None = None, verbose: bool = True, policy=None
    ) -> Tuple[int, List[str]]:
        """Simulate a single game and return (final_score, history_lines).

        If `seed` is provided the RNG is seeded for reproducibility.
        If `policy` is provided, it should be a function (game, total, combos) -> combo.
        """
        if seed is not None:
            random.seed(seed)

        history: List[str] = []
        turn = 1

        while True:
            if not self.open_boxes:
                history.append(f"All boxes closed on turn {turn}.")
                break

            total, dice_count = self.roll()
            combos = self.legal_combinations(total)
            history.append(f"Turn {turn}: rolled {dice_count} dice -> {total}")

            if not combos:
                history.append(f"No legal moves for {total}; game over.")
                break

            if policy is not None:
                chosen = policy(self, total, combos)
            else:
                # Default: greedy by count, break ties randomly
                max_len = max(len(c) for c in combos)
                best = [c for c in combos if len(c) == max_len]
                chosen = random.choice(best)
            self.apply_move(chosen)
            history.append(
                f"  Chose to close: {chosen} -> remaining: {self.open_boxes}"
            )
            turn += 1

        final = self.score()
        history.append(f"Final score: {final}")
        if verbose:
            for line in history:
                print(line)
        return final, history
