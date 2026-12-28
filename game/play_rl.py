import argparse
import pickle
import turtle
from pathlib import Path

from snake_env import ACTIONS, SnakeEnv


CELL_SIZE = 20


def best_action(
    q_table: dict[tuple[int, ...], list[float]],
    state: tuple[int, ...],
    safe_actions: list[int],
) -> int:
    values = q_table.get(state)
    if values is None:
        return safe_actions[0] if safe_actions else ACTIONS[0]
    return max(safe_actions, key=values.__getitem__)


def to_pixel(cell: tuple[int, int]) -> tuple[int, int]:
    return (cell[0] * CELL_SIZE, cell[1] * CELL_SIZE)


def make_square(color: str) -> turtle.Turtle:
    piece = turtle.Turtle()
    piece.speed(0)
    piece.shape("square")
    piece.color(color)
    piece.penup()
    return piece


def load_q_table(path: Path) -> dict[tuple[int, ...], list[float]]:
    with path.open("rb") as file:
        return pickle.load(file)


def play(model: Path, delay: int, seed: int | None = None) -> None:
    q_table = load_q_table(model)
    env = SnakeEnv()
    state = env.reset(seed=seed)

    screen = turtle.Screen()
    screen.title("Snake RL Player")
    screen.bgcolor("black")
    screen.setup(width=430, height=470)
    screen.tracer(0)

    head = make_square("green")
    food = turtle.Turtle()
    food.speed(0)
    food.shape("circle")
    food.color("red")
    food.penup()
    body_pieces: list[turtle.Turtle] = []

    pen = turtle.Turtle()
    pen.speed(0)
    pen.color("white")
    pen.penup()
    pen.hideturtle()
    pen.goto(0, 205)

    def render(message: str | None = None) -> None:
        while len(body_pieces) < max(0, len(env.snake) - 1):
            body_pieces.append(make_square("darkgreen"))

        head.goto(*to_pixel(env.snake[0]))
        food.goto(*to_pixel(env.food))

        for index, piece in enumerate(body_pieces):
            if index < len(env.snake) - 1:
                piece.showturtle()
                piece.goto(*to_pixel(env.snake[index + 1]))
            else:
                piece.hideturtle()

        pen.clear()
        label = f"Score: {env.score}"
        if message:
            label = f"{label}  {message}"
        pen.write(label, align="center", font=("Arial", 14, "normal"))
        screen.update()

    def tick() -> None:
        nonlocal state
        if env.done:
            render("Restarting")
            state = env.reset()
            screen.ontimer(tick, 700)
            return

        action = best_action(q_table, state, env.safe_actions())
        result = env.step(action)
        state = result.state
        render()
        screen.ontimer(tick, delay)

    render()
    screen.ontimer(tick, delay)
    screen.mainloop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Watch the trained RL Snake agent play.")
    parser.add_argument("--model", type=Path, default=Path("q_table.pkl"))
    parser.add_argument("--delay", type=int, default=70, help="Delay between moves in ms.")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    play(args.model, args.delay, args.seed)


if __name__ == "__main__":
    main()
