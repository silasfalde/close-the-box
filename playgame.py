from agent import mcts_load_policy, mcts_policy_saved, MCTS_POLICY_FILE
from closethebox import CloseTheBox


def print_boxes(boxes):
    print("Open boxes:", " ".join(str(b) for b in sorted(boxes)))


def main():
    print("=== Close the Box: CLI Assistant ===")
    print("Type 'quit' at any prompt to exit.")
    # Load MCTS policy
    stats = mcts_load_policy(MCTS_POLICY_FILE)
    game = CloseTheBox()
    while True:
        print_boxes(game.open_boxes)
        if not game.open_boxes:
            print("All boxes closed! You win!")
            break
        # Ask user for dice roll
        roll_input = input("Enter your dice roll total (or 'quit'): ").strip()
        if roll_input.lower() == "quit":
            print("Goodbye!")
            break
        if not roll_input.isdigit():
            print("Please enter a valid number.")
            continue
        total = int(roll_input)
        combos = game.legal_combinations(total)
        if not combos:
            print(
                f"No valid moves for roll {total}. Game over. Final score: {game.score()}"
            )
            break
        # Suggest best move
        best_move = mcts_policy_saved(game, total, combos, stats)
        print(f"Best move: close boxes {best_move}")
        # Ask user if they want to apply the move
        apply_input = input(
            "Apply this move? (y/n, or enter your own move as space-separated numbers): "
        ).strip()
        if apply_input.lower() == "y" or apply_input == "":
            move = best_move
        elif apply_input.lower() == "n":
            print("Move not applied. You may enter your own move next.")
            continue
        else:
            try:
                move = [int(x) for x in apply_input.split()]
                if sorted(move) not in [sorted(c) for c in combos]:
                    print("Invalid move for this roll. Try again.")
                    continue
            except Exception:
                print("Invalid input. Try again.")
                continue
        game.apply_move(move)
        print(f"Closed boxes: {move}\n")
        if not game.open_boxes:
            print("All boxes closed! You win!")
            break
        if game.score() == sum(game.open_boxes):
            # No progress, check if any moves left
            print("No more valid moves. Game over.")
            break
    print(
        f"Game ended. Final open boxes: {game.open_boxes}, final score: {game.score()}"
    )


if __name__ == "__main__":
    main()
