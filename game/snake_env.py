import random
from collections import deque
from dataclasses import dataclass, field
from typing import Iterable


Action = int
Direction = int
Cell = tuple[int, int]

STRAIGHT: Action = 0
TURN_LEFT: Action = 1
TURN_RIGHT: Action = 2

ACTIONS: tuple[Action, ...] = (STRAIGHT, TURN_LEFT, TURN_RIGHT)

UP: Direction = 0
RIGHT: Direction = 1
DOWN: Direction = 2
LEFT: Direction = 3

DIRECTIONS: tuple[Direction, ...] = (UP, RIGHT, DOWN, LEFT)
VECTORS: dict[Direction, Cell] = {
    UP: (0, 1),
    RIGHT: (1, 0),
    DOWN: (0, -1),
    LEFT: (-1, 0),
}
OPPOSITE: dict[Direction, Direction] = {
    UP: DOWN,
    RIGHT: LEFT,
    DOWN: UP,
    LEFT: RIGHT,
}


@dataclass
class StepResult:
    state: tuple[int, ...]
    reward: float
    done: bool
    score: int
    reason: str | None = None


@dataclass
class SnakeEnv:
    grid_radius: int = 9
    max_steps_without_food: int = 200
    rng: random.Random = field(default_factory=random.Random)

    snake: list[Cell] = field(default_factory=list)
    food: Cell = (0, 0)
    direction: Direction = RIGHT
    score: int = 0
    steps_without_food: int = 0
    done: bool = False

    def reset(self, seed: int | None = None) -> tuple[int, ...]:
        if seed is not None:
            self.rng.seed(seed)

        self.snake = [(0, 0)]
        self.direction = RIGHT
        self.score = 0
        self.steps_without_food = 0
        self.done = False
        self.food = self._new_food()
        return self.state()

    def step(self, action: Action) -> StepResult:
        if self.done:
            return StepResult(self.state(), 0.0, True, self.score, "already_done")

        if action not in ACTIONS:
            raise ValueError(f"Invalid action: {action}")

        old_exits = self.open_neighbor_count(self.snake[0])
        old_distance = self._food_distance(self.snake[0])
        self.direction = self._relative_direction(action)
        dx, dy = VECTORS[self.direction]
        head_x, head_y = self.snake[0]
        new_head = (head_x + dx, head_y + dy)

        if self._hits_wall(new_head):
            self.done = True
            return StepResult(self.state_for(new_head), -10.0, True, self.score, "wall")

        ate_food = new_head == self.food
        body_to_check = self.snake if ate_food else self.snake[:-1]
        if new_head in body_to_check:
            self.done = True
            return StepResult(self.state_for(new_head), -10.0, True, self.score, "self")

        self.snake.insert(0, new_head)
        reward = -0.03

        if ate_food:
            self.score += 1
            self.steps_without_food = 0
            self.food = self._new_food()
            reward = 12.0
        else:
            self.snake.pop()
            self.steps_without_food += 1
            new_distance = self._food_distance(new_head)
            reward += 0.04 if new_distance < old_distance else -0.04

        new_exits = self.open_neighbor_count(new_head)
        if new_exits == 0:
            reward -= 2.0
        elif new_exits < old_exits:
            reward -= 0.2

        if self.steps_without_food >= self.max_steps_without_food:
            self.done = True
            return StepResult(self.state(), -5.0, True, self.score, "timeout")

        return StepResult(self.state(), reward, False, self.score)

    def safe_actions(self, require_tail_path: bool = True) -> list[Action]:
        safe: list[Action] = []
        fallback: list[Action] = []
        check_tail_path = require_tail_path and len(self.snake) >= 8
        for action in ACTIONS:
            direction = self._relative_direction(action)
            new_head = self._neighbor(self.snake[0], direction)
            ate_food = new_head == self.food
            body_to_check = self.snake if ate_food else self.snake[:-1]
            if self._hits_wall(new_head) or new_head in body_to_check:
                continue

            fallback.append(action)
            if not check_tail_path:
                safe.append(action)
                continue

            if ate_food:
                tail = self.snake[-1]
                tail_blockers = self.snake[:-1]
            elif len(self.snake) > 1:
                tail = self.snake[-2]
                tail_blockers = self.snake[:-2]
            else:
                tail = new_head
                tail_blockers = []
            if self._has_path(new_head, tail, tail_blockers):
                safe.append(action)

        return safe or fallback or list(ACTIONS)

    def greedy_path_action(self) -> Action:
        safe = self.safe_actions(require_tail_path=True)
        best_action = safe[0]
        best_distance = float("inf")
        for action in safe:
            direction = self._relative_direction(action)
            new_head = self._neighbor(self.snake[0], direction)
            distance = self._food_distance(new_head)
            if distance < best_distance:
                best_distance = distance
                best_action = action
        return best_action

    def state(self) -> tuple[int, ...]:
        return self.state_for(self.snake[0])

    def state_for(self, head: Cell) -> tuple[int, ...]:
        food_dx = self._sign(self.food[0] - head[0])
        food_dy = self._sign(self.food[1] - head[1])
        relative_directions = self._relative_directions()
        danger = tuple(
            int(self._blocked(self._neighbor(head, direction)))
            for direction in relative_directions
        )
        food_relative = self._relative_food_direction(head)
        wall_distances = tuple(
            self._bucket_distance_to_wall(head, direction)
            for direction in relative_directions
        )
        tail_dx, tail_dy = self._tail_direction(head)
        open_neighbors = self.open_neighbor_count(head)
        return (
            *danger,
            *food_relative,
            food_dx,
            food_dy,
            *wall_distances,
            tail_dx,
            tail_dy,
            open_neighbors,
        )

    def occupied(self) -> set[Cell]:
        return set(self.snake)

    def cells(self) -> Iterable[Cell]:
        for y in range(self.grid_radius, -self.grid_radius - 1, -1):
            for x in range(-self.grid_radius, self.grid_radius + 1):
                yield (x, y)

    def open_neighbor_count(self, head: Cell) -> int:
        return sum(
            not self._blocked(self._neighbor(head, direction))
            for direction in DIRECTIONS
        )

    def reachability(self) -> tuple[int, bool, bool]:
        return self.reachability_from(self.snake[0])

    def reachability_from(self, start: Cell) -> tuple[int, bool, bool]:
        blocked = set(self.snake[1:-1])
        if self._hits_wall(start) or start in blocked:
            return (0, False, False)

        tail = self.snake[-1] if self.snake else start
        seen = {start}
        queue: deque[Cell] = deque([start])
        can_reach_food = start == self.food
        can_reach_tail = start == tail

        while queue:
            cell = queue.popleft()
            for direction in DIRECTIONS:
                neighbor = self._neighbor(cell, direction)
                if (
                    neighbor in seen
                    or neighbor in blocked
                    or self._hits_wall(neighbor)
                ):
                    continue
                seen.add(neighbor)
                queue.append(neighbor)
                if neighbor == self.food:
                    can_reach_food = True
                if neighbor == tail:
                    can_reach_tail = True

        return (len(seen), can_reach_food, can_reach_tail)

    def safe_space(self) -> int:
        return self.reachability()[0]

    def safe_space_from(self, start: Cell, blocked_cells: Iterable[Cell]) -> int:
        blocked = set(blocked_cells)
        if self._hits_wall(start) or start in blocked:
            return 0

        seen = {start}
        queue: deque[Cell] = deque([start])
        while queue:
            cell = queue.popleft()
            for direction in DIRECTIONS:
                neighbor = self._neighbor(cell, direction)
                if (
                    neighbor not in seen
                    and neighbor not in blocked
                    and not self._hits_wall(neighbor)
                ):
                    seen.add(neighbor)
                    queue.append(neighbor)
        return len(seen)

    def can_reach_food(self) -> bool:
        return self.can_reach_food_from(self.snake[0], self.snake[1:])

    def can_reach_food_from(self, start: Cell, blocked_cells: Iterable[Cell]) -> bool:
        return self._has_path(start, self.food, blocked_cells)

    def can_reach_tail(self) -> bool:
        return self.can_reach_tail_from(self.snake[0], self.snake[1:-1])

    def can_reach_tail_from(self, start: Cell, blocked_cells: Iterable[Cell]) -> bool:
        if not self.snake:
            return True
        return self._has_path(start, self.snake[-1], blocked_cells)

    def _new_food(self) -> Cell:
        occupied = set(self.snake)
        free_cells = [
            (x, y)
            for x in range(-self.grid_radius, self.grid_radius + 1)
            for y in range(-self.grid_radius, self.grid_radius + 1)
            if (x, y) not in occupied
        ]
        if not free_cells:
            self.done = True
            return self.snake[0]
        return self.rng.choice(free_cells)

    def _blocked(self, cell: Cell) -> bool:
        return self._hits_wall(cell) or cell in self.snake[:-1]

    def _hits_wall(self, cell: Cell) -> bool:
        x, y = cell
        return abs(x) > self.grid_radius or abs(y) > self.grid_radius

    def _neighbor(self, cell: Cell, direction: Direction) -> Cell:
        dx, dy = VECTORS[direction]
        return (cell[0] + dx, cell[1] + dy)

    def _relative_direction(self, action: Action) -> Direction:
        if action == STRAIGHT:
            return self.direction
        if action == TURN_LEFT:
            return (self.direction - 1) % len(DIRECTIONS)
        if action == TURN_RIGHT:
            return (self.direction + 1) % len(DIRECTIONS)
        raise ValueError(f"Invalid action: {action}")

    def _relative_directions(self) -> tuple[Direction, Direction, Direction]:
        return (
            self.direction,
            (self.direction - 1) % len(DIRECTIONS),
            (self.direction + 1) % len(DIRECTIONS),
        )

    def _relative_food_direction(self, head: Cell) -> tuple[int, int, int, int]:
        forward, left, right = self._relative_directions()
        food_vector = (self.food[0] - head[0], self.food[1] - head[1])
        return (
            int(self._dot(food_vector, VECTORS[forward]) > 0),
            int(self._dot(food_vector, VECTORS[left]) > 0),
            int(self._dot(food_vector, VECTORS[right]) > 0),
            int(food_vector == (0, 0)),
        )

    def _tail_direction(self, head: Cell) -> tuple[int, int]:
        if not self.snake:
            return (0, 0)
        tail = self.snake[-1]
        return (self._sign(tail[0] - head[0]), self._sign(tail[1] - head[1]))

    def _bucket_distance_to_wall(self, head: Cell, direction: Direction) -> int:
        dx, dy = VECTORS[direction]
        distance = 0
        cell = head
        while True:
            cell = (cell[0] + dx, cell[1] + dy)
            if self._hits_wall(cell):
                break
            distance += 1
        if distance <= 1:
            return 0
        if distance <= 3:
            return 1
        if distance <= 6:
            return 2
        return 3

    def _bucket_space(self, space: int) -> int:
        if space <= len(self.snake) + 2:
            return 0
        if space <= 20:
            return 1
        if space <= 80:
            return 2
        return 3

    def _has_path(self, start: Cell, target: Cell, blocked_cells: Iterable[Cell]) -> bool:
        if start == target:
            return True
        blocked = set(blocked_cells)
        blocked.discard(target)
        if self._hits_wall(start) or start in blocked:
            return False

        seen = {start}
        queue: deque[Cell] = deque([start])
        while queue:
            cell = queue.popleft()
            for direction in DIRECTIONS:
                neighbor = self._neighbor(cell, direction)
                if neighbor == target:
                    return True
                if (
                    neighbor not in seen
                    and neighbor not in blocked
                    and not self._hits_wall(neighbor)
                ):
                    seen.add(neighbor)
                    queue.append(neighbor)
        return False

    def _food_distance(self, cell: Cell) -> int:
        return abs(self.food[0] - cell[0]) + abs(self.food[1] - cell[1])

    @staticmethod
    def _dot(left: Cell, right: Cell) -> int:
        return left[0] * right[0] + left[1] * right[1]

    @staticmethod
    def _sign(value: int) -> int:
        if value > 0:
            return 1
        if value < 0:
            return -1
        return 0
