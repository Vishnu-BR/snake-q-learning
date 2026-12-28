# Snake with Q-learning

**Status — Core features complete**

The playable game, training menu, evaluation tools and replay mode are implemented. A short verification run trained a Q-table for 20 episodes, saved it, and evaluated it across 10 games.

Play Snake with the arrow keys, then watch an agent learn to reach food while avoiding walls and its own tail. You can train the agent without drawing each game and replay a saved model in a Turtle window.

## Play or train

Use Python 3.10 or newer with Tk support for Turtle. From the repository root, run the manual game.

```bash
cd game
python3 snake.py
```

From the same `game` folder, run `python3 rl_menu.py` to configure training, evaluate a saved Q-table, or watch the agent play.

## Compare training runs

This example saves a new Q-table and evaluates it over 100 games. Keep the evaluation seed fixed when comparing different training lengths.

```bash
python3 train_rl.py --episodes 10000 --output run-10k.pkl --seed 7
python3 evaluate_rl.py --model run-10k.pkl --games 100 --seed 1000
python3 play_rl.py --model run-10k.pkl
```

The evaluator reports the mean, median, minimum and maximum scores, plus how each game ended.

## How it works

[SnakeEnv](game/snake_env.py) describes the board using features such as nearby hazards, food direction and distance to walls. The agent chooses whether to continue straight or turn left or right. [The trainer](game/train_rl.py) updates a table of action values using rewards from each move and gradually reduces random exploration.

The game and training tools use the **Python standard library**, including **Turtle** for graphics and **pickle** for saved Q-tables. The separate [screen-based player](game/ai_player.py) uses **MSS** for screenshots, **OpenCV** and **NumPy** for image processing, and **PyWinCtl** and **PyAutoGUI** for window and keyboard control.
