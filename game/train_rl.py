import argparse
import pickle
import random
from collections import defaultdict, deque
from pathlib import Path

from snake_env import ACTIONS, SnakeEnv


QTable = dict[tuple[int, ...], list[float]]


def default_q_values() -> list[float]:
    return [0.0 for _ in ACTIONS]


def choose_action(
    q_table: QTable,
    state: tuple[int, ...],
    safe_actions: list[int],
    epsilon: float,
    rng: random.Random,
) -> int:
    if rng.random() < epsilon:
        return rng.choice(safe_actions)

    values = q_table[state]
    best_value = max(values[action] for action in safe_actions)
    best_actions = [action for action in safe_actions if values[action] == best_value]
    return rng.choice(best_actions)


def train(
    episodes: int,
    output_path: Path,
    seed: int,
    alpha: float,
    gamma: float,
    epsilon_start: float,
    epsilon_end: float,
    epsilon_decay: float,
) -> None:
    rng = random.Random(seed)
    env = SnakeEnv(rng=random.Random(seed))
    q_table: QTable = defaultdict(default_q_values)
    recent_scores: deque[int] = deque(maxlen=100)

    epsilon = epsilon_start
    for episode in range(1, episodes + 1):
        state = env.reset(seed=rng.randrange(10_000_000))
        done = False

        while not done:
            action = choose_action(
                q_table,
                state,
                env.safe_actions(require_tail_path=False),
                epsilon,
                rng,
            )
            result = env.step(action)
            old_value = q_table[state][action]
            next_best = max(q_table[result.state])
            target = result.reward + gamma * next_best * (not result.done)
            q_table[state][action] = old_value + alpha * (target - old_value)
            state = result.state
            done = result.done

        recent_scores.append(env.score)
        epsilon = max(epsilon_end, epsilon * epsilon_decay)

        if episode == 1 or episode % max(1, episodes // 10) == 0:
            avg_score = sum(recent_scores) / len(recent_scores)
            print(
                f"episode={episode} epsilon={epsilon:.3f} "
                f"score={env.score} avg100={avg_score:.2f}",
                flush=True,
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as file:
        pickle.dump(dict(q_table), file)

    print(f"saved={output_path} states={len(q_table)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a tabular Q-learning Snake agent.")
    parser.add_argument("--episodes", type=int, default=100_000)
    parser.add_argument("--output", type=Path, default=Path("q_table.pkl"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--alpha", type=float, default=0.12)
    parser.add_argument("--gamma", type=float, default=0.92)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.02)
    parser.add_argument("--epsilon-decay", type=float, default=0.9995)
    args = parser.parse_args()

    train(
        episodes=args.episodes,
        output_path=args.output,
        seed=args.seed,
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        epsilon_decay=args.epsilon_decay,
    )


if __name__ == "__main__":
    main()
