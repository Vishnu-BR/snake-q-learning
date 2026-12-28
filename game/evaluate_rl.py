import argparse
import pickle
import statistics
from pathlib import Path

from snake_env import ACTIONS, SnakeEnv


def load_q_table(path: Path) -> dict[tuple[int, ...], list[float]]:
    with path.open("rb") as file:
        return pickle.load(file)


def best_action(
    q_table: dict[tuple[int, ...], list[float]],
    state: tuple[int, ...],
    safe_actions: list[int],
) -> int:
    values = q_table.get(state)
    if values is None:
        return safe_actions[0] if safe_actions else ACTIONS[0]
    return max(safe_actions, key=values.__getitem__)


def evaluate(path: Path, games: int, seed: int) -> None:
    q_table = load_q_table(path)
    env = SnakeEnv()
    scores: list[int] = []
    reasons: dict[str, int] = {}

    for index in range(games):
        state = env.reset(seed=seed + index)
        while not env.done:
            action = best_action(q_table, state, env.safe_actions())
            result = env.step(action)
            state = result.state

        scores.append(env.score)
        reasons[result.reason or "unknown"] = reasons.get(result.reason or "unknown", 0) + 1

    print(f"games={games}")
    print(
        f"score mean={statistics.mean(scores):.2f} "
        f"median={statistics.median(scores):.1f} "
        f"min={min(scores)} max={max(scores)}"
    )
    print(f"death_causes={reasons}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved Snake Q-table.")
    parser.add_argument("--model", type=Path, default=Path("q_table.pkl"))
    parser.add_argument("--games", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args()
    evaluate(args.model, args.games, args.seed)


if __name__ == "__main__":
    main()
