import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import mss
import numpy as np
import pyautogui
import pywinctl as pwc


WINDOW_TITLE = "Snake AI Target"
CAPTURE_DELAY_SECONDS = 0.08
WINDOW_WAIT_SECONDS = 15


Point = Tuple[int, int]


@dataclass
class TargetWindow:
    left: int
    top: int
    width: int
    height: int

    @property
    def monitor(self) -> dict:
        return {
            "left": self.left,
            "top": self.top,
            "width": self.width,
            "height": self.height,
        }

    @property
    def center(self) -> Point:
        return (self.left + self.width // 2, self.top + self.height // 2)


def find_game_window(timeout: float = WINDOW_WAIT_SECONDS):
    deadline = time.time() + timeout
    while time.time() < deadline:
        matches = pwc.getWindowsWithTitle(WINDOW_TITLE)
        if matches:
            return matches[0]
        time.sleep(0.25)
    raise RuntimeError(f"Could not find a desktop window titled {WINDOW_TITLE!r}")


def get_window_bounds(window) -> TargetWindow:
    width = int(window.width)
    height = int(window.height)
    if width <= 0 or height <= 0:
        raise RuntimeError("Found the game window, but it has no captureable area")

    return TargetWindow(
        left=int(window.left),
        top=int(window.top),
        width=width,
        height=height,
    )


def focus_window(window, bounds: TargetWindow) -> None:
    try:
        if hasattr(window, "restore") and window.isMinimized:
            window.restore()
        window.activate()
    except Exception:
        pass

    pyautogui.click(*bounds.center)
    time.sleep(0.2)


def largest_blob_center(mask: np.ndarray, min_area: int = 20) -> Optional[Point]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < min_area:
        return None

    moments = cv2.moments(contour)
    if moments["m00"] == 0:
        return None

    return (int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"]))


def detect_positions(frame_bgra: np.ndarray) -> Tuple[Optional[Point], Optional[Point]]:
    frame = cv2.cvtColor(frame_bgra, cv2.COLOR_BGRA2BGR)
    b, g, r = cv2.split(frame)

    # Turtle draws the head as green (#008000) and food as red (#ff0000).
    # Keep the thresholds channel-based so capture color profiles do not matter much.
    green_mask = ((g > 105) & (r < 90) & (b < 90)).astype(np.uint8) * 255
    red_mask = ((r > 150) & (g < 110) & (b < 110)).astype(np.uint8) * 255

    kernel = np.ones((3, 3), np.uint8)
    green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, kernel)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)

    return largest_blob_center(green_mask), largest_blob_center(red_mask)


def choose_direction(head: Point, food: Point, last_head: Optional[Point]) -> str:
    dx = food[0] - head[0]
    dy = food[1] - head[1]
    horizontal = "right" if dx > 0 else "left"
    vertical = "down" if dy > 0 else "up"

    if last_head is None:
        current = None
    else:
        moved_x = head[0] - last_head[0]
        moved_y = head[1] - last_head[1]
        if abs(moved_x) > abs(moved_y):
            current = "right" if moved_x > 0 else "left"
        elif abs(moved_y) > 0:
            current = "down" if moved_y > 0 else "up"
        else:
            current = None

    opposite = {"up": "down", "down": "up", "left": "right", "right": "left"}
    candidates = (
        [horizontal, vertical]
        if abs(dx) >= abs(dy)
        else [vertical, horizontal]
    )

    for key in candidates:
        if current is None or key != opposite.get(current):
            return key

    return current or candidates[0]


def main() -> None:
    pyautogui.PAUSE = 0.01
    pyautogui.FAILSAFE = True

    window = find_game_window()
    bounds = get_window_bounds(window)
    focus_window(window, bounds)
    print(
        f"Controlling {WINDOW_TITLE!r} at "
        f"{bounds.left},{bounds.top} {bounds.width}x{bounds.height}",
        flush=True,
    )

    last_head = None
    last_key = None
    last_detection_warning = 0.0

    with mss.MSS() as sct:
        while True:
            try:
                bounds = get_window_bounds(window)
                frame = np.array(sct.grab(bounds.monitor))
                head, food = detect_positions(frame)

                if head and food:
                    key = choose_direction(head, food, last_head)
                    if key != last_key:
                        pyautogui.press(key)
                        last_key = key
                    last_head = head
                elif time.time() - last_detection_warning > 2:
                    print("Waiting for visible snake head and food...", flush=True)
                    last_detection_warning = time.time()

                time.sleep(CAPTURE_DELAY_SECONDS)
            except KeyboardInterrupt:
                break
            except Exception as exc:
                print(f"AI loop error: {exc}")
                time.sleep(0.5)


if __name__ == "__main__":
    main()
