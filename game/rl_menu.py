from dataclasses import dataclass
from pathlib import Path

from evaluate_rl import evaluate
from play_rl import play
from train_rl import train


@dataclass
class MenuConfig:
    episodes: int = 100_000
    model_path: Path = Path("q_table.pkl")
    seed: int = 7
    alpha: float = 0.12
    gamma: float = 0.92
    epsilon_start: float = 1.0
    epsilon_end: float = 0.02
    epsilon_decay: float = 0.9995
    evaluation_games: int = 100
    showcase_delay_ms: int = 70
    showcase_seed: int | None = None


def prompt_int(label: str, current: int, minimum: int | None = None) -> int:
    while True:
        raw = input(f"{label} [{current}]: ").strip()
        if not raw:
            return current
        try:
            value = int(raw)
        except ValueError:
            print("Enter a whole number.")
            continue
        if minimum is not None and value < minimum:
            print(f"Enter a value >= {minimum}.")
            continue
        return value


def prompt_optional_int(label: str, current: int | None) -> int | None:
    current_label = "random" if current is None else str(current)
    while True:
        raw = input(f"{label} [{current_label}]: ").strip().lower()
        if not raw:
            return current
        if raw in {"none", "random", "r"}:
            return None
        try:
            return int(raw)
        except ValueError:
            print("Enter a whole number, or 'random'.")


def prompt_float(
    label: str,
    current: float,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    while True:
        raw = input(f"{label} [{current}]: ").strip()
        if not raw:
            return current
        try:
            value = float(raw)
        except ValueError:
            print("Enter a number.")
            continue
        if minimum is not None and value < minimum:
            print(f"Enter a value >= {minimum}.")
            continue
        if maximum is not None and value > maximum:
            print(f"Enter a value <= {maximum}.")
            continue
        return value


def prompt_path(label: str, current: Path) -> Path:
    raw = input(f"{label} [{current}]: ").strip()
    return current if not raw else Path(raw)


def yes_no(label: str, default: bool = True) -> bool:
    suffix = "Y/n" if default else "y/N"
    while True:
        raw = input(f"{label} ({suffix}): ").strip().lower()
        if not raw:
            return default
        if raw in {"y", "yes"}:
            return True
        if raw in {"n", "no"}:
            return False
        print("Enter yes or no.")


def show_config(config: MenuConfig) -> None:
    print()
    print("Current RL Settings")
    print("-------------------")
    print(f"1. Training episodes      : {config.episodes}")
    print(f"2. Model path             : {config.model_path}")
    print(f"3. Random seed            : {config.seed}")
    print(f"4. Learning rate alpha    : {config.alpha}")
    print(f"5. Discount gamma         : {config.gamma}")
    print(f"6. Epsilon start          : {config.epsilon_start}")
    print(f"7. Epsilon end            : {config.epsilon_end}")
    print(f"8. Epsilon decay          : {config.epsilon_decay}")
    print(f"9. Evaluation games       : {config.evaluation_games}")
    print(f"10. Showcase delay ms     : {config.showcase_delay_ms}")
    seed_label = "random" if config.showcase_seed is None else str(config.showcase_seed)
    print(f"11. Showcase seed         : {seed_label}")
    print()


def edit_config(config: MenuConfig) -> None:
    while True:
        show_config(config)
        print("Enter a setting number to edit, or press Enter to return.")
        choice = input("Setting: ").strip()
        if not choice:
            return
        if choice == "1":
            config.episodes = prompt_int("Training episodes", config.episodes, minimum=1)
        elif choice == "2":
            config.model_path = prompt_path("Model path", config.model_path)
        elif choice == "3":
            config.seed = prompt_int("Random seed", config.seed)
        elif choice == "4":
            config.alpha = prompt_float("Learning rate alpha", config.alpha, 0.0, 1.0)
        elif choice == "5":
            config.gamma = prompt_float("Discount gamma", config.gamma, 0.0, 1.0)
        elif choice == "6":
            config.epsilon_start = prompt_float("Epsilon start", config.epsilon_start, 0.0, 1.0)
        elif choice == "7":
            config.epsilon_end = prompt_float("Epsilon end", config.epsilon_end, 0.0, 1.0)
        elif choice == "8":
            config.epsilon_decay = prompt_float("Epsilon decay", config.epsilon_decay, 0.0, 1.0)
        elif choice == "9":
            config.evaluation_games = prompt_int("Evaluation games", config.evaluation_games, 1)
        elif choice == "10":
            config.showcase_delay_ms = prompt_int("Showcase delay ms", config.showcase_delay_ms, 1)
        elif choice == "11":
            config.showcase_seed = prompt_optional_int("Showcase seed", config.showcase_seed)
        else:
            print("Unknown setting.")


def train_from_menu(config: MenuConfig) -> None:
    print()
    print("Training RL agent...")
    train(
        episodes=config.episodes,
        output_path=config.model_path,
        seed=config.seed,
        alpha=config.alpha,
        gamma=config.gamma,
        epsilon_start=config.epsilon_start,
        epsilon_end=config.epsilon_end,
        epsilon_decay=config.epsilon_decay,
    )
    if yes_no("Showcase the trained agent now", default=True):
        showcase(config)


def evaluate_from_menu(config: MenuConfig) -> None:
    if not config.model_path.exists():
        print(f"No model found at {config.model_path}. Train first or change the model path.")
        return
    print()
    evaluate(config.model_path, config.evaluation_games, seed=1000)


def showcase(config: MenuConfig) -> None:
    if not config.model_path.exists():
        print(f"No model found at {config.model_path}. Train first or change the model path.")
        return
    print("Launching showcase window. Close the Turtle window to return to the terminal.")
    play(config.model_path, config.showcase_delay_ms, config.showcase_seed)


def main() -> None:
    config = MenuConfig()
    while True:
        print()
        print("Snake RL Menu")
        print("-------------")
        print("1. Show current settings")
        print("2. Edit RL parameters")
        print("3. Train agent")
        print("4. Evaluate saved agent")
        print("5. Showcase saved agent")
        print("6. Quit")
        choice = input("Choose an option: ").strip()

        if choice == "1":
            show_config(config)
        elif choice == "2":
            edit_config(config)
        elif choice == "3":
            train_from_menu(config)
        elif choice == "4":
            evaluate_from_menu(config)
        elif choice == "5":
            showcase(config)
        elif choice == "6":
            print("Done.")
            return
        else:
            print("Choose 1, 2, 3, 4, 5, or 6.")


if __name__ == "__main__":
    main()
