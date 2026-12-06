from __future__ import annotations

import argparse
import contextlib
import functools
import json
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import chess
import chess.engine
import cv2
import numpy as np

ADB_PATH = (
    os.getenv("ADB_PATH")
    or shutil.which("adb")
    or r"C:\Users\neela\AppData\Local\Android\Sdk\platform-tools\adb.exe"
)
STOCKFISH_PATH = os.getenv(
    "STOCKFISH_PATH",
    str(
        Path(__file__).resolve().parent
        / "stockfish"
        / "stockfish"
        / "stockfish-windows-x86-64-universal.exe"
    ),
)
MOVE_TIME = float(os.getenv("MOVE_TIME", "2.5"))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", str(Path(__file__).resolve().parent / "output")))

CALIBRATION_FILE = OUTPUT_DIR / "calibration.json"
DEBUG_DIR = OUTPUT_DIR / "debug"
APP_PACKAGE = os.getenv("APP_PACKAGE", "")
BOARD_SIZE = 320
DIFF_THRESHOLD = 10.0
SETTLE_THRESHOLD = 3.0
SETTLE_TIMEOUT = 0.42
POLL_INTERVAL = 0.12
SCREENSHOT_TIMEOUT = 8.0
SCREENSHOT_RETRIES = 2
TAP_GAP = 0.06
OPPONENT_TIMEOUT = 180.0
ENGINE_THREADS = 2
ENGINE_HASH = 128
ENGINE_SKILL = 20
PIECE_TEXTURE_THRESHOLD = 8.0
PIECE_COLOR_LUMINANCE = 150.0
MOVE_MATCH_TOLERANCE = 2
MIN_OCCUPIED_SQUARES = 4


@dataclass
class Calibration:
    corners: list
    screen_width: int
    screen_height: int
    orientation: str
    user_color: str
    empty_lum: dict
    created_at: str


@dataclass
class Match:
    move: chess.Move
    cost: float
    missing: float
    unexpected: float
    color_penalty: float
    accepted: bool


@dataclass
class UIState:
    board: chess.Board
    centers: dict[int, tuple[int, int]]
    ply: int
    result: Optional[str]
    pieces: dict[int, tuple[bool, int]]


class Timer:
    def __init__(self) -> None:
        self.totals: dict[str, float] = {}
        self.counts: dict[str, int] = {}

    def add(self, name: str, seconds: float) -> None:
        self.totals[name] = self.totals.get(name, 0.0) + seconds
        self.counts[name] = self.counts.get(name, 0) + 1

    def line(self) -> str:
        return " | ".join(
            f"{name} {self.totals[name] * 1000.0 / max(1, self.counts[name]):.0f}ms"
            for name in sorted(self.totals)
        )


@contextlib.contextmanager
def measure(timer: Optional[Timer], name: str):
    if timer is None:
        yield
        return
    start = time.perf_counter()
    try:
        yield
    finally:
        timer.add(name, time.perf_counter() - start)


def save_debug(prefix: str, image: Optional[np.ndarray] = None, text: str = "") -> None:
    try:
        DEBUG_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        if image is not None:
            cv2.imwrite(str(DEBUG_DIR / f"{stamp}_{prefix}.png"), image)
        if text:
            (DEBUG_DIR / f"{stamp}_{prefix}.txt").write_text(text, encoding="utf-8")
    except Exception:
        pass


def restart_adb() -> None:
    for args in (["kill-server"], ["start-server"]):
        try:
            subprocess.run(
                [ADB_PATH, *args],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=8.0,
            )
        except subprocess.TimeoutExpired:
            pass
    time.sleep(0.5)


def run_adb(args: list[str], timeout: float = 4.0) -> bytes:
    cmd = [ADB_PATH, *args]
    for attempt in range(2):
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            if attempt == 0:
                restart_adb()
                continue
            raise
        if proc.returncode != 0:
            message = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"adb failed: {' '.join(cmd)}: {message}")
        return proc.stdout
    raise RuntimeError(f"adb failed: {' '.join(cmd)}")


def check_device() -> None:
    output = run_adb(["devices"], timeout=4.0).decode("utf-8", errors="replace")
    devices = [
        line
        for line in output.splitlines()[1:]
        if line.strip() and not line.startswith("List of devices")
    ]
    if not any("\tdevice" in line for line in devices):
        raise RuntimeError(
            "No authorized ADB device found. Connect USB, enable USB debugging, "
            "accept the computer prompt, then run `adb devices`."
        )


def decode_png(data: bytes) -> np.ndarray:
    if not data:
        raise RuntimeError("empty screencap data")
    pos = data.find(b"\x89PNG\r\n\x1a\n")
    if pos > 0:
        data = data[pos:]
    if not data:
        raise RuntimeError("empty screencap data")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        fixed = data.replace(b"\r\n", b"\n")
        image = cv2.imdecode(np.frombuffer(fixed, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("Could not decode screencap PNG bytes")
    return image


def screenshot() -> np.ndarray:
    errors = []
    modes = [
        ["exec-out", "screencap", "-p"],
        ["shell", "screencap", "-p"],
    ]
    for _ in range(SCREENSHOT_RETRIES):
        for mode in modes:
            try:
                return decode_png(run_adb(mode, timeout=SCREENSHOT_TIMEOUT))
            except (RuntimeError, subprocess.TimeoutExpired) as exc:
                errors.append(str(exc))
        time.sleep(0.2)
    raise RuntimeError(
        "screencap failed; ranked game may block screenshots: " + errors[-1]
    )


def order_quad(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64).reshape(4, 2)
    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1).reshape(-1)
    return np.array(
        [
            points[np.argmin(sums)],
            points[np.argmin(diffs)],
            points[np.argmax(sums)],
            points[np.argmax(diffs)],
        ],
        dtype=np.float64,
    )


def cluster_centers(values: list[tuple[float, float]], gap: float) -> list[float]:
    if not values:
        return []
    values = sorted(values)
    groups: list[list[tuple[float, float]]] = [[values[0]]]
    for value in values[1:]:
        mean = sum(v for v, _ in groups[-1]) / len(groups[-1])
        if abs(value[0] - mean) <= gap:
            groups[-1].append(value)
        else:
            groups.append([value])
    centers = []
    for group in groups:
        total = sum(weight for _, weight in group)
        if total <= 0:
            continue
        centers.append(sum(v * weight for v, weight in group) / total)
    return centers


def detect_corners(image: np.ndarray) -> Optional[list[list[float]]]:
    height, width = image.shape[:2]
    scale = min(1.0, 1000.0 / max(height, width))
    small = (
        cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else image.copy()
    )
    small_h, small_w = small.shape[:2]
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 60, 160)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour_quad = None
    contour_area = 0.0
    for contour in contours:
        area = abs(cv2.contourArea(contour))
        if area < 0.12 * small_w * small_h:
            continue
        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            continue
        approx = cv2.approxPolyDP(contour, 0.025 * perimeter, True)
        if len(approx) != 4:
            continue
        quad = order_quad(approx.reshape(4, 2))
        lengths = [
            float(np.linalg.norm(quad[(i + 1) % 4] - quad[i])) for i in range(4)
        ]
        short_side = min(lengths)
        if short_side <= 0:
            continue
        aspect = max(lengths) / short_side
        if aspect < 1.45 and area > contour_area:
            contour_area = area
            contour_quad = quad

    if contour_quad is not None:
        return (contour_quad / scale).tolist()

    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180.0,
        threshold=int(min(small_h, small_w) * 0.18),
        minLineLength=int(min(small_h, small_w) * 0.28),
        maxLineGap=15,
    )
    if lines is None:
        return None

    vertical: list[tuple[float, float]] = []
    horizontal: list[tuple[float, float]] = []
    for line in lines[:, 0, :]:
        x1, y1, x2, y2 = [float(v) for v in line]
        length = float(np.hypot(x2 - x1, y2 - y1))
        if length < min(small_h, small_w) * 0.25:
            continue
        angle = abs(float(np.degrees(np.arctan2(y2 - y1, x2 - x1))))
        if angle > 90:
            angle = 180 - angle
        if angle < 10:
            horizontal.append(((y1 + y2) / 2.0, length))
        elif angle > 80:
            vertical.append(((x1 + x2) / 2.0, length))

    xs = cluster_centers(vertical, small_w * 0.02)
    ys = cluster_centers(horizontal, small_h * 0.02)
    if len(xs) < 2 or len(ys) < 2:
        return None
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    if x1 - x0 < small_w * 0.35 or y1 - y0 < small_h * 0.35:
        return None
    quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
    return (quad / scale).tolist()


def parse_corners(text: str) -> list[list[float]]:
    parts = text.replace(",", " ").split()
    if len(parts) != 8:
        raise ValueError("Expected 8 numbers: TLx TLy TRx TRy BRx BRy BLx BLy")
    values = [float(part) for part in parts]
    return [
        [values[0], values[1]],
        [values[2], values[3]],
        [values[4], values[5]],
        [values[6], values[7]],
    ]


def warp_board(image: np.ndarray, corners: list[list[float]]) -> np.ndarray:
    source = np.float32(corners)
    target = np.float32(
        [[0, 0], [BOARD_SIZE - 1, 0], [BOARD_SIZE - 1, BOARD_SIZE - 1], [0, BOARD_SIZE - 1]]
    )
    matrix = cv2.getPerspectiveTransform(source, target)
    return cv2.warpPerspective(image, matrix, (BOARD_SIZE, BOARD_SIZE))


def square_signatures(board_image: np.ndarray) -> np.ndarray:
    cell = board_image.shape[0] / 8.0
    margin_low = 0.16
    margin_high = 0.84
    signatures = np.zeros((64, 14), dtype=np.float32)
    for row in range(8):
        for col in range(8):
            x0 = int(round((col + margin_low) * cell))
            x1 = int(round((col + margin_high) * cell))
            y0 = int(round((row + margin_low) * cell))
            y1 = int(round((row + margin_high) * cell))
            patch = board_image[y0:y1, x0:x1]
            if patch.size == 0:
                continue
            cx0 = int(round((col + 0.38) * cell))
            cx1 = int(round((col + 0.62) * cell))
            cy0 = int(round((row + 0.38) * cell))
            cy1 = int(round((row + 0.62) * cell))
            center = board_image[cy0:cy1, cx0:cx1]
            mean = patch.mean(axis=(0, 1))
            std = patch.std(axis=(0, 1))
            luminance = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).mean()
            center_mean = center.mean(axis=(0, 1))
            center_std = center.std(axis=(0, 1))
            center_luminance = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY).mean()
            signatures[row * 8 + col] = [
                *mean,
                *std,
                luminance,
                *center_mean,
                *center_std,
                center_luminance,
            ]
    return signatures


def sq_to_rowcol(square: chess.Square, orientation: str) -> tuple[int, int]:
    file_index = chess.square_file(square)
    rank_index = chess.square_rank(square)
    if orientation == "white_bottom":
        return 7 - rank_index, file_index
    return rank_index, 7 - file_index


def rowcol_to_sq(row: int, col: int, orientation: str) -> chess.Square:
    if orientation == "white_bottom":
        return chess.square(col, 7 - row)
    return chess.square(7 - col, row)


def signature_index(square: chess.Square, orientation: str) -> int:
    row, col = sq_to_rowcol(square, orientation)
    return row * 8 + col


def compute_empty_luminance(signatures: np.ndarray, orientation: str) -> dict:
    values = {"light": [], "dark": []}
    for square in chess.SQUARES:
        row, col = sq_to_rowcol(square, orientation)
        index = row * 8 + col
        if float(signatures[index, 10:13].mean()) >= PIECE_TEXTURE_THRESHOLD:
            continue
        key = "light" if (chess.square_file(square) + chess.square_rank(square)) % 2 else "dark"
        values[key].append(float(signatures[index, 13]))
    if not values["light"] or not values["dark"]:
        fallbacks = {"light": [], "dark": []}
        for square in chess.SQUARES:
            row, col = sq_to_rowcol(square, orientation)
            key = "light" if (chess.square_file(square) + chess.square_rank(square)) % 2 else "dark"
            fallbacks[key].append(float(signatures[row * 8 + col, 13]))
        if not fallbacks["light"] or not fallbacks["dark"]:
            median = float(np.median(signatures[:, 13]))
            return {"light": median, "dark": median}
        return {
            "light": float(np.median(fallbacks["light"])),
            "dark": float(np.median(fallbacks["dark"])),
        }
    return {
        "light": float(np.median(values["light"])),
        "dark": float(np.median(values["dark"])),
    }


def classify_signature(
    signatures: np.ndarray,
    baselines: dict,
    square: chess.Square,
    orientation: str,
) -> int:
    row, col = sq_to_rowcol(square, orientation)
    index = row * 8 + col
    texture = float(signatures[index, 10:13].mean())
    if texture < PIECE_TEXTURE_THRESHOLD:
        return 0
    luminance = float(signatures[index, 13])
    light = float(baselines.get("light", PIECE_COLOR_LUMINANCE))
    dark = float(baselines.get("dark", PIECE_COLOR_LUMINANCE))
    threshold = (light + dark) / 2.0
    if not 0.0 < threshold < 255.0:
        threshold = PIECE_COLOR_LUMINANCE
    return 1 if luminance > threshold else -1


def orientation_confidence(
    signatures: np.ndarray, orientation: str
) -> tuple[int, dict]:
    baselines = compute_empty_luminance(signatures, orientation)
    expected = 1 if orientation == "white_bottom" else -1
    score = 0
    for row in (0, 1):
        for col in range(8):
            square = rowcol_to_sq(row, col, orientation)
            if classify_signature(signatures, baselines, square, orientation) == -expected:
                score += 1
    for row in (6, 7):
        for col in range(8):
            square = rowcol_to_sq(row, col, orientation)
            if classify_signature(signatures, baselines, square, orientation) == expected:
                score += 1
    return score, baselines


def save_calibration(calibration: Calibration) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CALIBRATION_FILE.write_text(json.dumps(asdict(calibration), indent=2), encoding="utf-8")


def load_calibration() -> Calibration:
    data = json.loads(CALIBRATION_FILE.read_text(encoding="utf-8"))
    return Calibration(**data)


def create_calibration(args: argparse.Namespace) -> Calibration:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    image = screenshot()
    image_path = OUTPUT_DIR / "calibration_screenshot.png"
    cv2.imwrite(str(image_path), image)
    corners = detect_corners(image)
    if corners is None:
        print(f"Board corners could not be detected. Screenshot saved to {image_path}")
        text = args.corners or input(
            "Enter full-resolution corners TL TR BR BL as 'x,y x,y x,y x,y': "
        )
        corners = parse_corners(text)

    warped = warp_board(image, corners)
    signatures = square_signatures(warped)
    white_score, white_baselines = orientation_confidence(signatures, "white_bottom")
    black_score, black_baselines = orientation_confidence(signatures, "black_bottom")

    color = args.color
    if color is None and max(white_score, black_score) < 20:
        print(f"Color could not be detected reliably. Screenshot saved to {image_path}")
        color = input("Are you playing White or Black? [w/b]: ").strip().lower()
        color = "white" if color.startswith("w") else "black"

    if color is not None:
        orientation = "white_bottom" if color.startswith("w") else "black_bottom"
        baselines = white_baselines if orientation == "white_bottom" else black_baselines
    elif white_score >= black_score:
        orientation = "white_bottom"
        baselines = white_baselines
        color = "white"
    else:
        orientation = "black_bottom"
        baselines = black_baselines
        color = "black"

    calibration = Calibration(
        corners=corners,
        screen_width=int(image.shape[1]),
        screen_height=int(image.shape[0]),
        orientation=orientation,
        user_color=color,
        empty_lum=baselines,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    save_calibration(calibration)
    print(
        f"Calibration saved: orientation={orientation}, user_color={color}, "
        f"confidence white={white_score}/32 black={black_score}/32"
    )
    return calibration


def capture_signature(calibration: Calibration, timer: Optional[Timer] = None):
    with measure(timer, "screenshot"):
        image = screenshot()
    with measure(timer, "warp"):
        warped = warp_board(image, calibration.corners)
    with measure(timer, "signature"):
        signatures = square_signatures(warped)
    return signatures, image


def square_diff(before: np.ndarray, after: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    distance = np.abs(before - after).mean(axis=1)
    luminance_distance = np.abs(before[:, 6] - after[:, 6]) * 0.5
    distance = np.maximum(distance, luminance_distance)
    return distance, distance > DIFF_THRESHOLD


def settle_signature(
    calibration: Calibration,
    timer: Optional[Timer],
    initial: Optional[np.ndarray] = None,
    timeout: float = SETTLE_TIMEOUT,
) -> np.ndarray:
    previous = initial if initial is not None else capture_signature(calibration, timer)[0]
    deadline = time.monotonic() + timeout
    stable = 0
    while time.monotonic() < deadline and stable < 2:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(0.12, remaining))
        current, _ = capture_signature(calibration, timer)
        distance, _ = square_diff(previous, current)
        if float(distance.mean()) < SETTLE_THRESHOLD:
            stable += 1
        else:
            stable = 0
        previous = current
    return previous


@functools.lru_cache(maxsize=16)
def perspective_matrix(corners_key: tuple) -> np.ndarray:
    source = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    destination = np.float32(corners_key)
    return cv2.getPerspectiveTransform(source, destination)


def point_to_screen(col_units: float, row_units: float, calibration: Calibration) -> tuple[int, int]:
    corners_key = tuple((float(p[0]), float(p[1])) for p in calibration.corners)
    matrix = perspective_matrix(corners_key)
    point = np.array([[[col_units / 8.0, row_units / 8.0]]], dtype=np.float32)
    mapped = cv2.perspectiveTransform(point, matrix)[0][0]
    return int(round(float(mapped[0]))), int(round(float(mapped[1])))


def square_center(square: chess.Square, calibration: Calibration) -> tuple[int, int]:
    row, col = sq_to_rowcol(square, calibration.orientation)
    return point_to_screen(col + 0.5, row + 0.5, calibration)


def tap(x: int, y: int) -> None:
    run_adb(["shell", "input", "tap", str(x), str(y)], timeout=2.0)


def safe_swipe_point(x: int, y: int, calibration: Calibration) -> tuple[int, int]:
    margin_x = calibration.screen_width * 0.07
    margin_y = calibration.screen_height * 0.03
    return (
        int(round(min(max(x, margin_x), calibration.screen_width - margin_x))),
        int(round(min(max(y, margin_y), calibration.screen_height - margin_y))),
    )


def swipe(x1: int, y1: int, x2: int, y2: int, duration: int = 120) -> None:
    run_adb(
        ["shell", "input", "swipe", str(x1), str(y1), str(x2), str(y2), str(duration)],
        timeout=2.0,
    )


def expected_squares(
    board: chess.Board, move: chess.Move, previous_move: Optional[chess.Move]
) -> tuple[set[int], set[int]]:
    required = {move.from_square, move.to_square}
    if board.is_en_passant(move):
        captured = chess.square(
            chess.square_file(move.to_square), chess.square_rank(move.from_square)
        )
        required.add(captured)
    if board.is_castling(move):
        if move.to_square == chess.G1:
            required.update({chess.H1, chess.F1})
        elif move.to_square == chess.C1:
            required.update({chess.A1, chess.D1})
        elif move.to_square == chess.G8:
            required.update({chess.H8, chess.F8})
        elif move.to_square == chess.C8:
            required.update({chess.A8, chess.D8})
    allowed = set(required)
    if previous_move is not None:
        allowed.update({previous_move.from_square, previous_move.to_square})
    return required, allowed


def occupancy_after_move(board: chess.Board, move: chess.Move) -> dict[int, int]:
    candidate = board.copy(stack=False)
    candidate.push(move)
    return occupancy_from_board(candidate)


def score_move(
    board: chess.Board,
    before: np.ndarray,
    after: np.ndarray,
    move: chess.Move,
    previous_move: Optional[chess.Move],
    calibration: Calibration,
    distance: np.ndarray,
    changed: np.ndarray,
) -> Match:
    required, allowed = expected_squares(board, move, previous_move)
    required_indices = {
        signature_index(square, calibration.orientation) for square in required
    }
    allowed_indices = {
        signature_index(square, calibration.orientation) for square in allowed
    }
    missing = sum(
        max(0.0, DIFF_THRESHOLD - float(distance[index]))
        for index in required_indices
        if not changed[index]
    )
    unexpected = min(
        500.0,
        sum(
            float(distance[index])
            for index in np.flatnonzero(changed)
            if int(index) not in allowed_indices
        ),
    )
    expected = occupancy_after_move(board, move)
    target = occupancy_from_signatures(after, calibration)
    mismatch = sum(expected[square] != target[square] for square in chess.SQUARES)
    cost = float(mismatch) * 10.0 + missing + unexpected * 0.1
    accepted = (
        bool(changed.any())
        and mismatch <= MOVE_MATCH_TOLERANCE
        and missing <= 40.0
        and unexpected <= 300.0
    )
    return Match(move, cost, missing, unexpected, float(mismatch), accepted)


def choose_move(
    board: chess.Board,
    before: np.ndarray,
    after: np.ndarray,
    previous_move: Optional[chess.Move],
    calibration: Calibration,
    distance: Optional[np.ndarray] = None,
    changed: Optional[np.ndarray] = None,
) -> Optional[chess.Move]:
    if distance is None or changed is None:
        distance, changed = square_diff(before, after)
    if not changed.any():
        return None
    target = occupancy_from_signatures(after, calibration)
    before_target = occupancy_from_signatures(before, calibration)
    if occupancy_mismatch(board, before_target) > 4:
        return None
    matches = []
    for move in board.legal_moves:
        candidate = board.copy(stack=False)
        candidate.push(move)
        mismatch = occupancy_mismatch(candidate, target)
        if mismatch > MOVE_MATCH_TOLERANCE:
            continue
        match = score_move(
            board, before, after, move, previous_move, calibration, distance, changed
        )
        if match.accepted:
            matches.append(match)
    if not matches:
        return None
    matches.sort(key=lambda match: (match.cost, 0 if match.move.promotion == chess.QUEEN else 1))
    best = matches[0]
    if best.cost > 0.0 and len(matches) > 1:
        for other in matches[1:]:
            same_route = (
                other.move.from_square == best.move.from_square
                and other.move.to_square == best.move.to_square
            )
            if not same_route and other.cost - best.cost < 2.0:
                return None
    return best.move


def verify_move(
    board: chess.Board,
    before: np.ndarray,
    after: np.ndarray,
    move: chess.Move,
    previous_move: Optional[chess.Move],
    calibration: Calibration,
) -> bool:
    distance, changed = square_diff(before, after)
    match = score_move(
        board, before, after, move, previous_move, calibration, distance, changed
    )
    return match.accepted


def execute_move(
    move: chess.Move,
    board: chess.Board,
    before: np.ndarray,
    previous_move: Optional[chess.Move],
    calibration: Calibration,
    timer: Timer,
) -> tuple[np.ndarray, bool]:
    start_x, start_y = square_center(move.from_square, calibration)
    end_x, end_y = square_center(move.to_square, calibration)
    last_after = before
    for attempt in range(2):
        with measure(timer, "tap"):
            if attempt == 0:
                tap(start_x, start_y)
                time.sleep(TAP_GAP)
                tap(end_x, end_y)
            else:
                sx, sy = safe_swipe_point(start_x, start_y, calibration)
                ex, ey = safe_swipe_point(end_x, end_y, calibration)
                swipe(sx, sy, ex, ey, duration=140)
            time.sleep(TAP_GAP)
            if move.promotion is not None:
                row, col = sq_to_rowcol(move.to_square, calibration.orientation)
                promotion_row_shift = 1.25 if row == 0 else -1.25
                promo_x, promo_y = point_to_screen(
                    col + 0.5, row + 0.5 + promotion_row_shift, calibration
                )
                tap(promo_x, promo_y)
            time.sleep(0.12)
        after, img = capture_signature(calibration, timer)
        after = settle_signature(calibration, timer, after, timeout=0.5)
        distance, changed = square_diff(before, after)
        if int(changed.sum()) >= 48:
            save_debug("vision_capture_glitch", img, f"move={move.uci()} changed={int(changed.sum())}")
            retry, _ = capture_signature(calibration, timer)
            retry = settle_signature(calibration, timer, retry, timeout=0.25)
            retry_distance, retry_changed = square_diff(before, retry)
            if int(retry_changed.sum()) < 48:
                after, distance, changed = retry, retry_distance, retry_changed
            elif looks_like_result(retry) or ui_result_detected():
                return retry, False
        with measure(timer, "verify"):
            accepted = verify_move(board, before, after, move, previous_move, calibration)
        last_after = after
        if accepted:
            return after, True
        if int(changed.sum()) == 0 and attempt < 1:
            print("Move not registered, retrying with taps")
            continue
    return last_after, False


def looks_like_result(signatures: np.ndarray) -> bool:
    center = signatures[:, 13]
    patch = signatures[:, 6]
    if float(center.std()) < 8.0:
        return True
    if float(patch.mean()) < 30.0:
        return True
    occupied = int((signatures[:, 10:13].mean(axis=1) >= PIECE_TEXTURE_THRESHOLD).sum())
    if occupied < MIN_OCCUPIED_SQUARES:
        return True
    return False


def ui_result_detected() -> bool:
    xml = ui_dump_xml()
    if not xml:
        return False
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return False
    labels = {
        "checkmate", "you won", "you lost", "victory", "draw", "draw by stalemate",
        "game over", "resignation", "stalemate", "you have won", "you have lost",
    }
    for node in root.iter("node"):
        if node.get("text", "").strip().lower() in labels:
            return True
    return False


def wait_for_move(
    board: chess.Board,
    baseline: np.ndarray,
    previous_move: Optional[chess.Move],
    calibration: Calibration,
    timer: Timer,
    history: list[chess.Board],
    timeout: float = OPPONENT_TIMEOUT,
) -> tuple[chess.Board, np.ndarray, Optional[chess.Move], str]:
    start = time.monotonic()
    heartbeat = start
    last = baseline
    strange_since: Optional[float] = None
    last_resync = start
    user_side = chess.WHITE if calibration.user_color == "white" else chess.BLACK
    while time.monotonic() - start < timeout:
        time.sleep(POLL_INTERVAL)
        current, _ = capture_signature(calibration, timer)
        if time.monotonic() - heartbeat > 10.0:
            print("waiting for opponent...")
            heartbeat = time.monotonic()

        distance, changed = square_diff(last, current)
        if not changed.any():
            last = current
            if board.turn == user_side:
                return board, current, None, "user"
            if looks_like_result(current):
                return board, current, None, "result"
            continue

        current = settle_signature(calibration, timer, current, timeout=0.35)
        target = occupancy_from_signatures(current, calibration)
        base_distance, base_changed = square_diff(baseline, current)

        if base_changed.any():
            move = choose_move(
                board, baseline, current, previous_move, calibration, base_distance, base_changed
            )
            if move is not None:
                board.push(move)
                return board, current, move, "opponent"

        if occupancy_mismatch(board, target) <= 1:
            last = current
            if board.turn == user_side:
                return board, current, None, "user"
            continue

        if looks_like_result(current) and ui_result_detected():
            return board, current, None, "result"

        now = time.monotonic()
        should_resync = (
            strange_since is None
            or now - strange_since > 1.4
        ) and now - last_resync > 0.8
        if should_resync:
            strange_since = now
            last_resync = now
            resynced = resync_board(
                board, current, history + [board], calibration,
                max_nodes=1500, max_depth=3,
            )
            if occupancy_mismatch(resynced, target) <= MOVE_MATCH_TOLERANCE:
                common = 0
                old_stack = board.move_stack
                new_stack = resynced.move_stack
                while common < min(len(old_stack), len(new_stack)) and old_stack[common] == new_stack[common]:
                    common += 1
                detected = new_stack[common] if common < len(new_stack) else None
                board = resynced
                print(f"Board recovered by resync: {detected.uci() if detected else 'turn corrected'}")
                if board.turn == user_side:
                    return board, current, detected, "user"
                if detected is not None:
                    return board, current, detected, "opponent"
                return board, current, None, "timeout"

        last = current
    return board, last, None, "timeout"


def occupancy_from_board(board: chess.Board) -> dict[int, int]:
    result = {}
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        result[square] = 0 if piece is None else (1 if piece.color == chess.WHITE else -1)
    return result


def occupancy_from_signatures(
    signatures: np.ndarray, calibration: Calibration
) -> dict[int, int]:
    result = {}
    for square in chess.SQUARES:
        result[square] = classify_signature(
            signatures, calibration.empty_lum, square, calibration.orientation
        )
    return result


def occupancy_mismatch(board: chess.Board, target: dict[int, int]) -> int:
    observed = occupancy_from_board(board)
    return sum(observed[square] != target[square] for square in chess.SQUARES)


def resync_board(
    current: chess.Board,
    signatures: np.ndarray,
    history: list[chess.Board],
    calibration: Calibration,
    max_nodes: int = 3000,
    max_depth: int = 4,
) -> chess.Board:
    target = occupancy_from_signatures(signatures, calibration)
    current_copy = current.copy(stack=True)
    current_mismatch = occupancy_mismatch(current_copy, target)
    candidates = [board.copy(stack=True) for board in history[-8:]]
    candidates.append(current_copy)
    best = min(candidates, key=lambda board: occupancy_mismatch(board, target))
    best_mismatch = occupancy_mismatch(best, target)
    if current_mismatch <= MOVE_MATCH_TOLERANCE and best_mismatch >= current_mismatch:
        best, best_mismatch = current_copy, current_mismatch
    if best_mismatch <= MOVE_MATCH_TOLERANCE:
        return best

    queue = deque([(best.copy(stack=True), 0)])
    seen = {best.fen()}
    nodes = 0
    while queue and nodes < max_nodes:
        board, depth = queue.popleft()
        mismatch = occupancy_mismatch(board, target)
        if mismatch < best_mismatch:
            best = board.copy(stack=True)
            best_mismatch = mismatch
        if mismatch <= MOVE_MATCH_TOLERANCE:
            break
        if depth >= max_depth or mismatch > 10:
            continue
        for move in board.legal_moves:
            board.push(move)
            key = board.fen()
            if key not in seen:
                seen.add(key)
                queue.append((board.copy(stack=True), depth + 1))
                nodes += 1
            board.pop()

    print(f"Resync best match has {best_mismatch} square mismatches")
    return best


def eval_text(info: dict) -> str:
    score = info.get("score")
    if score is None:
        return "eval n/a"
    relative = score.relative
    if relative.is_mate():
        return f"mate {relative.mate()}"
    return f"{relative.cp / 100.0:+.2f}"


def san_of_last(board: chess.Board, move: chess.Move) -> str:
    previous = board.copy(stack=True)
    while previous.move_stack and previous.move_stack[-1] != move:
        previous.pop()
    if previous.move_stack and previous.move_stack[-1] == move:
        previous.pop()
    return previous.san(move)


def result_text(board: chess.Board, user_color: str) -> str:
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return "Game still in progress"
    if outcome.winner is None:
        reason = outcome.termination.name.replace("_", " ").lower()
        return f"Draw ({reason})"
    user_side = chess.WHITE if user_color == "white" else chess.BLACK
    winner = "You won" if outcome.winner == user_side else "You lost"
    return f"{winner} by {outcome.termination.name.replace('_', ' ').lower()}"


def ui_dump_xml() -> Optional[str]:
    try:
        data = run_adb(
            ["exec-out", "uiautomator", "dump", "--compressed", "/dev/stdout"],
            timeout=8.0,
        )
        text = data.decode("utf-8", errors="replace")
        start = text.find("<?xml")
        end = text.find("</hierarchy>")
        if start >= 0 and end >= 0:
            return text[start : end + len("</hierarchy>")]
    except (RuntimeError, subprocess.TimeoutExpired):
        pass

    path = "/sdcard/window.xml"
    for command in (
        f"uiautomator dump --compressed {path} >/dev/null && cat {path} && rm -f {path}",
        f"uiautomator dump {path} >/dev/null && cat {path} && rm -f {path}",
    ):
        try:
            data = run_adb(["shell", command], timeout=8.0)
        except (RuntimeError, subprocess.TimeoutExpired):
            continue
        text = data.decode("utf-8", errors="replace")
        start = text.find("<?xml")
        end = text.find("</hierarchy>")
        if start >= 0 and end >= 0:
            return text[start : end + len("</hierarchy>")]
    return None


def parse_bounds(text: str) -> tuple[int, int, int, int]:
    match = re.search(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]", text)
    if match is None:
        return 0, 0, 1, 1
    return tuple(int(value) for value in match.groups())


def normalize_san(text: str) -> Optional[str]:
    text = re.sub(r"^\d+\s*\.{1,3}\s*", "", text.strip())
    parts = text.split()
    if not parts:
        return None
    san = parts[0]
    if san.startswith("0-0"):
        return san.replace("0", "O")
    if san.startswith("o-o"):
        return san.upper()
    if san and san[0].islower() and san[0] in "kqrbn":
        if san[0] != "b" or len(san) == 1 or san[1] not in "x12345678":
            return san[0].upper() + san[1:]
    return san


def ui_scale(root: ET.Element, calibration: Calibration) -> tuple[float, float]:
    bounds = parse_bounds(root.get("bounds", ""))
    first_node = root.find("node")
    fallback = parse_bounds(first_node.get("bounds", "")) if first_node is not None else (0, 0, 1, 1)
    if (bounds[2] - bounds[0]) < calibration.screen_width * 0.5 or (
        bounds[3] - bounds[1]
    ) < calibration.screen_height * 0.5:
        bounds = fallback
    if (bounds[2] - bounds[0]) < calibration.screen_width * 0.5 or (
        bounds[3] - bounds[1]
    ) < calibration.screen_height * 0.5:
        bounds = (0, 0, calibration.screen_width, calibration.screen_height)
    return (
        calibration.screen_width / max(1, bounds[2] - bounds[0]),
        calibration.screen_height / max(1, bounds[3] - bounds[1]),
    )


def read_ui_state(
    calibration: Calibration, timer: Optional[Timer] = None
) -> Optional[UIState]:
    with measure(timer, "ui-dump"):
        xml = ui_dump_xml()
    if not xml:
        return None
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return None

    board_view = root.find(".//*[@resource-id='com.chess:id/chessBoardView']")
    history = root.find(".//*[@resource-id='com.chess:id/moveHistoryView']")

    scale_x, scale_y = ui_scale(root, calibration)
    centers: dict[int, tuple[int, int]] = {}
    ui_pieces: dict[int, tuple[bool, int]] = {}
    piece_codes = {
        "Pawn": chess.PAWN,
        "Knight": chess.KNIGHT,
        "Bishop": chess.BISHOP,
        "Rook": chess.ROOK,
        "Queen": chess.QUEEN,
        "King": chess.KING,
    }

    def collect_board(container) -> tuple[dict, dict]:
        c: dict[int, tuple[int, int]] = {}
        p: dict[int, tuple[bool, int]] = {}
        for node in container.iter("node"):
            desc = node.get("content-desc", "")
            x0, y0, x1, y1 = parse_bounds(node.get("bounds", ""))
            center = (
                int(round((x0 + x1) / 2.0 * scale_x)),
                int(round((y0 + y1) / 2.0 * scale_y)),
            )
            piece_match = re.match(
                r"(White|Black) (Pawn|Knight|Bishop|Rook|Queen|King) on ([a-h][1-8])$",
                desc,
            )
            empty_match = re.match(r"([a-h][1-8]), empty$", desc)
            if piece_match:
                square = chess.parse_square(piece_match.group(3))
                c[square] = center
                p[square] = (piece_match.group(1) == "White", piece_codes[piece_match.group(2)])
            elif empty_match:
                c[chess.parse_square(empty_match.group(1))] = center
        return c, p

    if board_view is not None:
        centers, ui_pieces = collect_board(board_view)

    if len(centers) != 64:
        # Generic fallback: find smallest container with 64 square nodes.
        best = None
        best_area = None
        for node in root.iter("node"):
            c, p = collect_board(node)
            if len(c) != 64:
                continue
            x0, y0, x1, y1 = parse_bounds(node.get("bounds", ""))
            area = max(1, (x1 - x0) * (y1 - y0))
            if best_area is None or area < best_area:
                best_area = area
                best = (c, p)
        if best is not None:
            centers, ui_pieces = best

    if len(centers) != 64:
        return None

    sans: list[str] = []
    if history is not None:
        move_ids = {"com.chess:id/whiteMoveText", "com.chess:id/blackMoveText"}
        for node in history.iter("node"):
            if node.get("resource-id") in move_ids:
                san = normalize_san(node.get("text", ""))
                if san:
                    sans.append(san)

    board = chess.Board()
    for san in sans:
        variants = [san]
        if san and san[0].islower() and san[0] in "kqrbn":
            variants.append(san[0].upper() + san[1:])
        for candidate in variants:
            try:
                board.push_san(candidate)
                break
            except ValueError:
                continue
        else:
            try:
                board.push(chess.Move.from_uci(san.lower()))
            except ValueError:
                break

    ui_board = chess.Board(None)
    for square, (color, piece_type) in ui_pieces.items():
        ui_board.set_piece_at(square, chess.Piece(piece_type, color))
    if ui_board.board_fen() != board.board_fen():
        board = ui_board
        board.turn = chess.WHITE if len(sans) % 2 == 0 else chess.BLACK
        rights = 0
        if ui_board.piece_at(chess.E1) == chess.Piece(chess.KING, chess.WHITE):
            if ui_board.piece_at(chess.H1) == chess.Piece(chess.ROOK, chess.WHITE):
                rights |= chess.BB_H1
            if ui_board.piece_at(chess.A1) == chess.Piece(chess.ROOK, chess.WHITE):
                rights |= chess.BB_A1
        if ui_board.piece_at(chess.E8) == chess.Piece(chess.KING, chess.BLACK):
            if ui_board.piece_at(chess.H8) == chess.Piece(chess.ROOK, chess.BLACK):
                rights |= chess.BB_H8
            if ui_board.piece_at(chess.A8) == chess.Piece(chess.ROOK, chess.BLACK):
                rights |= chess.BB_A8
        board.castling_rights = rights
        if not board.is_valid():
            board = chess.Board()

    result = None
    result_labels = {
        "checkmate",
        "you won",
        "you lost",
        "victory",
        "draw",
        "game over",
        "resignation",
    }
    for node in root.iter("node"):
        text = node.get("text", "").strip()
        if text.lower() in result_labels:
            result = text
            break

    return UIState(board, centers, len(board.move_stack), result, ui_pieces)


def ui_user_side(state: UIState) -> bool:
    white_king = state.board.king(chess.WHITE)
    black_king = state.board.king(chess.BLACK)
    if white_king is not None and black_king is not None:
        white_y = state.centers.get(white_king, (0, 0))[1]
        black_y = state.centers.get(black_king, (0, 0))[1]
        if white_y != black_y:
            return chess.WHITE if white_y > black_y else chess.BLACK

    white = [
        state.centers[square][1]
        for square in chess.SQUARES
        if state.board.piece_at(square)
        and state.board.piece_at(square).color == chess.WHITE
    ]
    black = [
        state.centers[square][1]
        for square in chess.SQUARES
        if state.board.piece_at(square)
        and state.board.piece_at(square).color == chess.BLACK
    ]
    if not white or not black:
        return chess.WHITE
    return chess.WHITE if float(np.median(white)) > float(np.median(black)) else chess.BLACK


def ui_board_pieces(board: chess.Board) -> dict[int, tuple[bool, int]]:
    return {
        square: (piece.color, piece.piece_type)
        for square, piece in board.piece_map().items()
    }


def ui_match_move(
    board: chess.Board, state: UIState, max_plies: int = 2
) -> Optional[tuple[chess.Board, chess.Move]]:
    target = state.pieces

    def search(
        current: chess.Board, depth: int
    ) -> Optional[tuple[chess.Board, chess.Move]]:
        for move in current.legal_moves:
            candidate = current.copy(stack=True)
            candidate.push(move)
            if ui_board_pieces(candidate) == target:
                return candidate, move
            if depth + 1 < max_plies:
                found = search(candidate, depth + 1)
                if found is not None:
                    return found
        return None

    return search(board, 0)


def ui_promotion_queen_center(calibration: Calibration) -> Optional[tuple[int, int]]:
    xml = ui_dump_xml()
    if not xml:
        return None
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return None
    scale_x, scale_y = ui_scale(root, calibration)
    for node in root.iter("node"):
        label = f"{node.get('text', '')} {node.get('content-desc', '')}".lower()
        if "queen" in label and node.get("clickable") == "true":
            x0, y0, x1, y1 = parse_bounds(node.get("bounds", ""))
            return (
                int(round((x0 + x1) / 2.0 * scale_x)),
                int(round((y0 + y1) / 2.0 * scale_y)),
            )
    return None


def execute_ui_move(
    move: chess.Move,
    board: chess.Board,
    state: UIState,
    calibration: Calibration,
    timer: Timer,
) -> tuple[Optional[UIState], bool]:
    expected = board.copy(stack=True)
    expected.push(move)
    expected_pieces = ui_board_pieces(expected)
    last_state: Optional[UIState] = None
    fresh = read_ui_state(calibration, timer) or state
    start = fresh.centers.get(move.from_square)
    end = fresh.centers.get(move.to_square)
    if start is None or end is None:
        return None, False

    for attempt in range(3):
        mode = "tap" if attempt % 2 == 0 else "swipe"
        with measure(timer, "tap"):
            if mode == "swipe":
                sx, sy = safe_swipe_point(start[0], start[1], calibration)
                ex, ey = safe_swipe_point(end[0], end[1], calibration)
                swipe(sx, sy, ex, ey, duration=160)
            else:
                tap(start[0], start[1])
                time.sleep(TAP_GAP)
                tap(end[0], end[1])
            time.sleep(TAP_GAP)
            if move.promotion is not None:
                for _ in range(3):
                    queen = ui_promotion_queen_center(calibration)
                    if queen is not None:
                        tap(queen[0], queen[1])
                        time.sleep(0.08)
                        break
                    time.sleep(0.1)
            time.sleep(0.15)

        stable = 0
        for _ in range(4):
            new_state = read_ui_state(calibration, timer)
            if new_state is None:
                time.sleep(0.08)
                continue
            last_state = new_state
            if new_state.pieces == expected_pieces:
                stable += 1
                if stable >= 2:
                    return new_state, True
            else:
                stable = 0
            # If board changed into a legal progression, accept it to avoid bad retries.
            if new_state.pieces != ui_board_pieces(board):
                matched = ui_match_move(board, new_state, 1)
                if matched is not None:
                    return new_state, True
            time.sleep(0.08)

    return last_state, False


def wait_ui_move(
    board: chess.Board,
    calibration: Calibration,
    timer: Timer,
    timeout: float = OPPONENT_TIMEOUT,
) -> tuple[chess.Board, UIState, Optional[chess.Move]]:
    start = time.monotonic()
    heartbeat = start
    baseline = ui_board_pieces(board)
    candidate: Optional[tuple[chess.Board, chess.Move]] = None
    state = read_ui_state(calibration, timer)
    if state is None:
        raise RuntimeError("Accessibility board reader stopped working")
    while time.monotonic() - start < timeout:
        time.sleep(POLL_INTERVAL)
        state = read_ui_state(calibration, timer)
        if state is None:
            continue
        if state.result is not None:
            return board, state, None
        if state.pieces == baseline:
            candidate = None
        else:
            matched = ui_match_move(board, state)
            if matched is not None:
                plies = len(matched[0].move_stack) - len(board.move_stack)
                if plies == 1 or (
                    candidate is not None and candidate[0].fen() == matched[0].fen()
                ):
                    return matched[0], state, matched[1]
                candidate = matched
                continue
        if time.monotonic() - heartbeat > 10.0:
            print("waiting for opponent...")
            heartbeat = time.monotonic()
    return board, state, None


def read_ui_state_retry(calibration: Calibration, timer: Optional[Timer], attempts: int = 8, delay: float = 0.4) -> Optional[UIState]:
    for _ in range(attempts):
        state = read_ui_state(calibration, timer)
        if state is not None:
            return state
        time.sleep(delay)
    return None


def play_ui_game(calibration: Calibration, timer: Timer) -> int:
    state = read_ui_state_retry(calibration, timer)
    if state is None:
        return 1
    print("Using accessibility board reader; screenshots are not needed")
    board = state.board
    user_side = ui_user_side(state)
    print(f"Detected side: {'white' if user_side == chess.WHITE else 'black'}")
    print(f"Board turn: {'white' if board.turn == chess.WHITE else 'black'}")

    engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
    try:
        options = {"Threads": ENGINE_THREADS, "Hash": ENGINE_HASH}
        if "Skill Level" in engine.options:
            options["Skill Level"] = ENGINE_SKILL
        if "UCI_LimitStrength" in engine.options:
            options["UCI_LimitStrength"] = False
        engine.configure(options)

        if board.turn != user_side:
            board, state, move = wait_ui_move(board, calibration, timer)
            if state.result:
                print(f"Result: {state.result}")
                return 0
            if move is not None:
                opponent_san = san_of_last(board, move)
                print(f"opponent {board.fullmove_number}... {opponent_san}")

        while True:
            if (board.is_valid() and board.is_game_over(claim_draw=True)) or state.result:
                print(result_text(board, calibration.user_color))
                if state.result:
                    print(f"Result screen: {state.result}")
                break

            if board.turn != user_side:
                board, state, move = wait_ui_move(board, calibration, timer)
                if state.result:
                    print(f"Result screen: {state.result}")
                    break
                if move is not None:
                    opponent_san = san_of_last(board, move)
                    print(f"opponent {board.fullmove_number}... {opponent_san}")
                    continue
                latest = read_ui_state_retry(calibration, timer)
                if latest is not None and latest.pieces != ui_board_pieces(board):
                    matched = ui_match_move(board, latest, 2)
                    if matched is not None:
                        base_plies = len(board.move_stack)
                        board, move = matched
                        state = latest
                        if len(board.move_stack) - base_plies > 1:
                            move = board.move_stack[base_plies]
                        print(f"opponent {board.fullmove_number}... {san_of_last(board, move)} (recovered)")
                continue

            move_started = time.perf_counter()
            before_board = board.copy(stack=True)
            with measure(timer, "engine"):
                result = engine.play(before_board, chess.engine.Limit(time=MOVE_TIME), info=chess.engine.INFO_ALL)
            move = result.move
            if move is None:
                print(result_text(board, calibration.user_color))
                break
            san = before_board.san(move)
            evaluation = eval_text(result.info or {})

            state_after, accepted = execute_ui_move(move, before_board, state, calibration, timer)
            if not accepted:
                latest = state_after or read_ui_state_retry(calibration, timer)
                if latest is None:
                    print("Accessibility board reader unavailable; retrying")
                    state = read_ui_state_retry(calibration, timer, attempts=20, delay=0.5) or state
                    continue
                matched = ui_match_move(before_board, latest, 2)
                if matched is not None:
                    base_plies = len(before_board.move_stack)
                    board, registered = matched
                    state = latest
                    if len(board.move_stack) - base_plies > 1:
                        print(f"opponent {board.fullmove_number}... {san_of_last(board, registered)}")
                    else:
                        print(f"Move registered late: {san_of_last(board, registered)}")
                    continue
                if latest.pieces == ui_board_pieces(before_board):
                    print("Move rejected; stopping instead of moving twice")
                    break
                print("Board changed unexpectedly; resyncing")
                board = latest.board
                state = latest
                if board.turn == user_side:
                    print("Could not confirm the move; stopping instead of moving twice")
                    break
                continue

            state = state_after or read_ui_state_retry(calibration, timer) or state
            board = before_board.copy(stack=True)
            board.push(move)
            if state.pieces != ui_board_pieces(board):
                matched = ui_match_move(before_board, state, 2)
                if matched is not None:
                    base_plies = len(before_board.move_stack)
                    board, registered = matched
                    if len(board.move_stack) - base_plies > 1:
                        print(f"opponent {board.fullmove_number}... {san_of_last(board, registered)}")
            elapsed = time.perf_counter() - move_started
            print(f"you {board.fullmove_number}. {san} | eval {evaluation} | move {elapsed:.2f}s | {timer.line()}")

            if (board.is_valid() and board.is_game_over(claim_draw=True)) or state.result:
                print(result_text(board, calibration.user_color))
                if state.result:
                    print(f"Result screen: {state.result}")
                    break

        print(f"Final: {board.result(claim_draw=True)}")
        print(f"Timing averages: {timer.line()}")
        return 0
    finally:
        engine.quit()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--corners", type=str)
    parser.add_argument("--color", choices=["white", "black"])
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    check_device()

    if args.calibrate or not CALIBRATION_FILE.exists():
        calibration = create_calibration(args)
    else:
        calibration = load_calibration()

    print(
        f"Config: ADB_PATH={ADB_PATH} STOCKFISH_PATH={STOCKFISH_PATH} "
        f"MOVE_TIME={MOVE_TIME:.2f} OUTPUT_DIR={OUTPUT_DIR}"
    )
    print(
        f"Calibration: {calibration.screen_width}x{calibration.screen_height}, "
        f"user={calibration.user_color}, bottom={calibration.orientation}"
    )

    timer = Timer()
    ui_state = read_ui_state(calibration, timer)
    if ui_state is not None:
        detected_color = "white" if ui_user_side(ui_state) == chess.WHITE else "black"
        if detected_color != calibration.user_color:
            calibration.user_color = detected_color
            calibration.orientation = (
                "white_bottom" if detected_color == "white" else "black_bottom"
            )
            try:
                save_calibration(calibration)
            except OSError:
                pass
        return play_ui_game(calibration, timer)

    timer = Timer()
    board = chess.Board()
    history = [board.copy(stack=True)]
    signatures, _ = capture_signature(calibration, timer)
    signatures = settle_signature(calibration, timer, signatures)
    board = resync_board(board, signatures, history, calibration)
    history = [board.copy(stack=True)]
    startup_mismatch = occupancy_mismatch(
        board, occupancy_from_signatures(signatures, calibration)
    )
    if startup_mismatch > MOVE_MATCH_TOLERANCE:
        raise RuntimeError(
            f"Board does not match a game started from the initial position "
            f"({startup_mismatch} square mismatches). Start a new game from the "
            "initial position, or enable the accessibility board reader, then retry."
        )
    if board.move_stack:
        print(f"Startup resync: {board.move_stack[-1].uci()} | turn={'white' if board.turn else 'black'}")

    engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
    try:
        options = {"Threads": ENGINE_THREADS, "Hash": ENGINE_HASH}
        if "Skill Level" in engine.options:
            options["Skill Level"] = ENGINE_SKILL
        if "UCI_LimitStrength" in engine.options:
            options["UCI_LimitStrength"] = False
        engine.configure(options)

        user_side = chess.WHITE if calibration.user_color == "white" else chess.BLACK
        last_move = history[-1].move_stack[-1] if history[-1].move_stack else None

        while True:
            if board.is_valid() and board.is_game_over(claim_draw=True):
                print(result_text(board, calibration.user_color))
                break

            if board.turn != user_side:
                board, signatures, move, status = wait_for_move(
                    board, signatures, last_move, calibration, timer, history
                )
                if status == "result" or (
                    looks_like_result(signatures) and ui_result_detected()
                ):
                    print("Result screen detected")
                    print(result_text(board, calibration.user_color))
                    break
                if status == "opponent" and move is not None:
                    history.append(board.copy(stack=True))
                    last_move = move
                    print(f"opponent {board.fullmove_number}... {san_of_last(board, move)}")
                    continue
                if board.turn == user_side:
                    if status != "user":
                        print("Resync indicates your turn; continuing")
                    history = [board.copy(stack=True)]
                    last_move = board.move_stack[-1] if board.move_stack else None
                    continue
                board = resync_board(board, signatures, history, calibration)
                history = [board.copy(stack=True)]
                last_move = board.move_stack[-1] if board.move_stack else None
                print("Opponent move not detected; resyncing")
                continue

            move_started = time.perf_counter()
            before_board = board.copy(stack=True)
            before_signatures = signatures.copy()
            with measure(timer, "engine"):
                engine_result = engine.play(
                    board,
                    chess.engine.Limit(time=MOVE_TIME),
                    info=chess.engine.INFO_ALL,
                )
            move = engine_result.move
            if move is None:
                print(result_text(board, calibration.user_color))
                break

            san = before_board.san(move)
            evaluation = eval_text(engine_result.info or {})
            previous_for_verify = before_board.move_stack[-1] if before_board.move_stack else None
            accepted = False
            for _ in range(2):
                signatures, accepted = execute_move(
                    move, before_board, before_signatures, previous_for_verify,
                    calibration, timer,
                )
                if accepted:
                    break
                if looks_like_result(signatures) and ui_result_detected():
                    break
                distance, changed = square_diff(before_signatures, signatures)
                if changed.any():
                    break

            elapsed = time.perf_counter() - move_started
            if accepted:
                board = before_board.copy(stack=True)
                board.push(move)
                history.append(board.copy(stack=True))
                last_move = move
                print(
                    f"you {board.fullmove_number}. {san} | eval {evaluation} | "
                    f"move {elapsed:.2f}s | {timer.line()}"
                )
                continue

            distance, changed = square_diff(before_signatures, signatures)
            failed_match = score_move(
                before_board, before_signatures, signatures, move,
                previous_for_verify, calibration, distance, changed,
            )
            print(
                f"Move not detected: {move.uci()} changed={np.flatnonzero(changed).tolist()} "
                f"missing={failed_match.missing:.0f} mismatches={failed_match.color_penalty:.0f}"
            )
            if looks_like_result(signatures) and ui_result_detected():
                print(result_text(board, calibration.user_color))
                break
            if not changed.any():
                print("Move was not registered; stopping instead of tapping again")
                break
            board = resync_board(before_board, signatures, history, calibration)
            history = [board.copy(stack=True)]
            last_move = board.move_stack[-1] if board.move_stack else None
            print(
                f"resync turn={'white' if board.turn else 'black'} | "
                f"move {elapsed:.2f}s | {timer.line()}"
            )
            if board.turn == user_side:
                print("Could not confirm the move; stopping instead of moving twice")
                break

        print(f"Final: {board.result(claim_draw=True)}")
        print(f"Timing averages: {timer.line()}")
        return 0
    finally:
        engine.quit()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Stopped")
        raise SystemExit(130)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
