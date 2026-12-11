import pygame
import random
import sys
import os
import atexit
import numpy as np
from agent import Agent

pygame.init()

WIDTH = 600
HEIGHT = 600
CELL_SIZE = 20
VIEW_R = 3  # radius of the body-memory view (3 -> 7x7 window)
FPS = 30  # starting speed. Press SPACE in the window to toggle fast (uncapped) training.

BLACK = (13, 17, 23)
GRID = (24, 30, 39)
GREEN = (46, 204, 113)
DARK_GREEN = (32, 150, 90)
RED = (255, 75, 75)
WHITE = (240, 245, 255)
DARK_RED = (160, 35, 45)

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Snake AI")

clock = pygame.time.Clock()

font = pygame.font.SysFont("Arial", 25, bold=True)
small_font = pygame.font.SysFont("Arial", 17)


class SnakeGame:

    def __init__(self):
        self.reset()

    def reset(self):
        self.snake = [(300, 300), (280, 300), (260, 300)]
        self.direction = (CELL_SIZE, 0)
        self.food = self.spawn_food()
        self.score = 0
        self.game_over = False
        self.frame = 0

    def spawn_food(self):
        while True:
            x = random.randrange(0, WIDTH, CELL_SIZE)
            y = random.randrange(0, HEIGHT, CELL_SIZE)

            if (x, y) not in self.snake:
                return (x, y)

    def is_collision(self, point):
        return point in self.snake

    def food_distance(self, point):
        dx = abs(point[0] - self.food[0])
        dy = abs(point[1] - self.food[1])
        return min(dx, WIDTH - dx) + min(dy, HEIGHT - dy)

    def get_state(self):

        head_x, head_y = self.snake[0]
        dx, dy = self.direction

        right_dir = (-dy, dx)
        left_dir = (dy, -dx)

        def is_danger(direction):

            x = (head_x + direction[0]) % WIDTH
            y = (head_y + direction[1]) % HEIGHT

            return (x, y) in self.snake[:-1]

        danger_straight = is_danger((dx, dy))
        danger_right = is_danger(right_dir)
        danger_left = is_danger(left_dir)

        # Trap detection: if the free space reachable after a move is
        # smaller than the snake's length, that move leads into a dead end.
        body_set = set(self.snake[:-1])
        snake_len = len(self.snake)

        def reachable(start):

            if start in body_set:
                return 0

            seen = {start}
            stack = [start]

            while stack and len(seen) <= snake_len:
                x, y = stack.pop()

                for ddx, ddy in (
                    (CELL_SIZE, 0), (-CELL_SIZE, 0),
                    (0, CELL_SIZE), (0, -CELL_SIZE)
                ):
                    n = ((x + ddx) % WIDTH, (y + ddy) % HEIGHT)

                    if n not in seen and n not in body_set:
                        seen.add(n)
                        stack.append(n)

            return len(seen)

        def is_trap(direction):

            cell = (
                (head_x + direction[0]) % WIDTH,
                (head_y + direction[1]) % HEIGHT
            )

            return reachable(cell) < snake_len

        trap_straight = is_trap((dx, dy))
        trap_right = is_trap(right_dir)
        trap_left = is_trap(left_dir)

        moving_left = self.direction == (-CELL_SIZE, 0)
        moving_right = self.direction == (CELL_SIZE, 0)
        moving_up = self.direction == (0, -CELL_SIZE)
        moving_down = self.direction == (0, CELL_SIZE)

        # Calculate shortest direction towards food,
        # considering the wraparound boundaries.

        food_dx = (
            self.food[0] - head_x + WIDTH // 2
        ) % WIDTH - WIDTH // 2

        food_dy = (
            self.food[1] - head_y + HEIGHT // 2
        ) % HEIGHT - HEIGHT // 2

        food_left = food_dx < 0
        food_right = food_dx > 0
        food_up = food_dy < 0
        food_down = food_dy > 0

        # Food direction relative to the snake's own heading
        food_ahead = food_dx * dx + food_dy * dy > 0
        food_rel_right = food_dx * right_dir[0] + food_dy * right_dir[1] > 0
        food_rel_left = food_dx * left_dir[0] + food_dy * left_dir[1] > 0

        state = [
            danger_straight,
            danger_right,
            danger_left,
            moving_left,
            moving_right,
            moving_up,
            moving_down,
            food_left,
            food_right,
            food_up,
            food_down,
            trap_straight,
            trap_right,
            trap_left,
            food_ahead,
            food_rel_right,
            food_rel_left
        ]

        # Body memory: a 7x7 view around the head, rotated so "up" is the
        # direction the snake is facing. A cell is 1 if a body segment will
        # still be sitting there by the time the head could reach it
        # (the tail keeps moving away, so far-end segments free up sooner).
        seg_index = {seg: i for i, seg in enumerate(self.snake)}

        for b in range(VIEW_R, -VIEW_R - 1, -1):      # forward -> backward
            for a in range(-VIEW_R, VIEW_R + 1):      # left -> right

                if a == 0 and b == 0:
                    continue

                cell = (
                    (head_x + a * right_dir[0] + b * dx) % WIDTH,
                    (head_y + a * right_dir[1] + b * dy) % HEIGHT
                )

                idx = seg_index.get(cell)

                if idx is None or idx == 0:
                    state.append(0)
                else:
                    steps_to_reach = abs(a) + abs(b)
                    state.append(1 if steps_to_reach < snake_len - idx else 0)

        return np.array(state, dtype=int)

    def handle_events(self):

        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

            if event.type == pygame.KEYDOWN:

                if event.key == pygame.K_UP and self.direction != (0, CELL_SIZE):
                    self.direction = (0, -CELL_SIZE)

                elif event.key == pygame.K_DOWN and self.direction != (0, -CELL_SIZE):
                    self.direction = (0, CELL_SIZE)

                elif event.key == pygame.K_LEFT and self.direction != (CELL_SIZE, 0):
                    self.direction = (-CELL_SIZE, 0)

                elif event.key == pygame.K_RIGHT and self.direction != (-CELL_SIZE, 0):
                    self.direction = (CELL_SIZE, 0)

                elif event.key == pygame.K_r and self.game_over:
                    self.reset()

    def update(self):

        if self.game_over:
            return 0

        self.frame += 1

        head_x, head_y = self.snake[0]
        dx, dy = self.direction

        new_head = (
            (head_x + dx) % WIDTH,
            (head_y + dy) % HEIGHT
        )

        eating = new_head == self.food

        body = self.snake if eating else self.snake[:-1]

        # Die on self-collision, or if the snake wanders too long without eating
        if new_head in body or self.frame > 100 * len(self.snake):
            self.game_over = True
            return -10

        old_dist = self.food_distance(self.snake[0])

        self.snake.insert(0, new_head)

        if eating:
            self.score += 1
            self.frame = 0
            self.food = self.spawn_food()
            return 10

        self.snake.pop()

        # Small shaping reward: closer to food = +0.1, farther = -0.1
        new_dist = self.food_distance(new_head)
        return 0.1 if new_dist < old_dist else -0.1

    def draw_grid(self):

        for x in range(0, WIDTH, CELL_SIZE):
            pygame.draw.line(screen, GRID, (x, 0), (x, HEIGHT))

        for y in range(0, HEIGHT, CELL_SIZE):
            pygame.draw.line(screen, GRID, (0, y), (WIDTH, y))

    def draw_snake(self):

        for i, segment in enumerate(reversed(self.snake)):

            x, y = segment

            color = GREEN if i == len(self.snake) - 1 else DARK_GREEN

            rect = pygame.Rect(
                x + 1,
                y + 1,
                CELL_SIZE - 2,
                CELL_SIZE - 2
            )

            pygame.draw.rect(screen, color, rect, border_radius=6)

        head_x, head_y = self.snake[0]

        pygame.draw.rect(
            screen,
            GREEN,
            (head_x + 1, head_y + 1, CELL_SIZE - 2, CELL_SIZE - 2),
            border_radius=7
        )

        if self.direction == (CELL_SIZE, 0):
            eyes = [(head_x + 14, head_y + 5), (head_x + 14, head_y + 14)]

        elif self.direction == (-CELL_SIZE, 0):
            eyes = [(head_x + 5, head_y + 5), (head_x + 5, head_y + 14)]

        elif self.direction == (0, -CELL_SIZE):
            eyes = [(head_x + 5, head_y + 5), (head_x + 14, head_y + 5)]

        else:
            eyes = [(head_x + 5, head_y + 14), (head_x + 14, head_y + 14)]

        for eye in eyes:
            pygame.draw.circle(screen, WHITE, eye, 3)
            pygame.draw.circle(screen, BLACK, eye, 1)

    def draw_food(self):

        x, y = self.food

        pygame.draw.circle(screen, DARK_RED, (x + 10, y + 10), 10)
        pygame.draw.circle(screen, RED, (x + 10, y + 10), 7)
        pygame.draw.circle(screen, WHITE, (x + 7, y + 6), 2)

    def draw(self):

        screen.fill(BLACK)

        self.draw_grid()
        self.draw_food()
        self.draw_snake()

        score_text = font.render(f"SCORE: {self.score}", True, WHITE)
        screen.blit(score_text, (15, 12))

        if self.game_over:

            overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 170))
            screen.blit(overlay, (0, 0))

            title = font.render("GAME OVER", True, RED)
            restart = small_font.render("Training continues...", True, WHITE)

            screen.blit(title, title.get_rect(center=(WIDTH // 2, HEIGHT // 2 - 15)))

            screen.blit(
                restart,
                restart.get_rect(center=(WIDTH // 2, HEIGHT // 2 + 20))
            )

        pygame.display.flip()


def main():

    game = SnakeGame()
    agent = Agent()

    n_games = 0
    record = 0
    steps = 0

    fps = FPS

    # Saved checkpoints live next to this script.
    #   python game.py        -> continue from the latest checkpoint
    #   python game.py best   -> start from the best-scoring checkpoint
    #   python game.py fresh  -> ignore checkpoints and train from scratch
    here = os.path.dirname(os.path.abspath(__file__))
    latest_path = os.path.join(here, "snake_latest.npz")
    best_path = os.path.join(here, "snake_best.npz")

    if "fresh" not in sys.argv:
        meta = agent.load(best_path if "best" in sys.argv else latest_path)

        if meta is not None:
            n_games = meta["n_games"]
            record = meta["record"]
            agent.epsilon = max(1, 80 - n_games)
            print(f"Loaded saved model: {n_games} games, record {record}")

    def save_latest():
        agent.save(latest_path, n_games, record)

    # Saves on window close and on Ctrl+C too
    atexit.register(save_latest)

    state = game.get_state()

    while True:

        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

            # SPACE toggles between fast training and watchable speed
            if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                fps = 0 if fps else 30

        action = agent.get_action(state)

        dx, dy = game.direction

        if action == [1, 0, 0]:
            pass

        elif action == [0, 1, 0]:
            game.direction = (-dy, dx)

        elif action == [0, 0, 1]:
            game.direction = (dy, -dx)

        reward = game.update()

        done = game.game_over

        next_state = game.get_state()

        agent.remember(
            state,
            action,
            reward,
            next_state,
            done
        )

        agent.train_replay()

        steps += 1

        if done:

            agent.train_long_memory()

            n_games += 1

            if game.score > record:
                record = game.score
                agent.save(best_path, n_games, record)

            if n_games % 25 == 0:
                save_latest()

            agent.epsilon = max(1, 80 - n_games)

            print(
                f"Game: {n_games} | "
                f"Score: {game.score} | "
                f"Record: {record} | "
                f"Epsilon: {agent.epsilon}"
            )

            game.draw()
            clock.tick(fps)

            game.reset()

            state = game.get_state()

            continue

        state = next_state

        # In fast mode, only draw every 20th frame to save time
        if fps != 0 or steps % 20 == 0:
            game.draw()

        clock.tick(fps)


if __name__ == "__main__":
    main()