
import cv2
import numpy as np
import os
import sys
import time


# ---------------- Configuration ----------------
VIDEO_PATH = r"C:\nuv\Flask\her.mp4"
COLS = 140                # Number of ASCII characters per row
CELL_W = 8                # Character cell width (pixels)
CELL_H = 10               # Character cell height (pixels)
FPS = 30
INTRO_DURATION = 2.5      # Scatter-to-eyes intro duration (seconds)

# Dark-to-bright ASCII characters
ASCII_CHARS = ".:-=+*#%@"


def build_glyph_atlas(chars, cell_w, cell_h):
    """Pre-renders each ASCII character as a grayscale NumPy tile."""
    glyphs = np.zeros((len(chars), cell_h, cell_w), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.30
    thickness = 1

    for i, ch in enumerate(chars):
        if ch == " ":
            continue
        tile = np.zeros((cell_h, cell_w), dtype=np.uint8)
        (tw, th), _ = cv2.getTextSize(ch, font, font_scale, thickness)
        x = max(0, (cell_w - tw) // 2)
        y = min(cell_h - 1, max(th, (cell_h + th) // 2))
        cv2.putText(tile, ch, (x, y), font, font_scale, 240, thickness, cv2.LINE_AA)
        glyphs[i] = tile

    return glyphs


def find_content_bounds(cap, threshold=15, sample_step=15):
    """Samples frames to detect top/bottom black letterbox bars."""
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    top, bot, h = None, None, None

    for idx in range(0, max(total_frames, 1), sample_step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if h is None:
            h = gray.shape[0]
        nz = np.where(gray.max(axis=1) > threshold)[0]
        if len(nz):
            f_top, f_bot = int(nz[0]), int(nz[-1]) + 1
            top = f_top if top is None else min(top, f_top)
            bot = f_bot if bot is None else max(bot, f_bot)

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    if h is None or top is None or bot is None or bot <= top:
        return None
    return max(0, top - 2), min(h, bot + 2)


def load_video_frames(path, cols):
    """Loads video frames, computes global contrast, and maps to ASCII indices."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"Error: Could not open video '{path}'")
        sys.exit(1)

    bounds = find_content_bounds(cap)
    raw_frames = []
    rows = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if bounds is not None:
            gray = gray[bounds[0]:bounds[1], :]
        if rows is None:
            h, w = gray.shape
            rows = max(1, int(cols * (h / w) * (CELL_W / CELL_H)))
        small = cv2.resize(gray, (cols, rows), interpolation=cv2.INTER_AREA)
        raw_frames.append(small.astype(np.float32))

    cap.release()

    if not raw_frames:
        print("Error: No frames found in video.")
        sys.exit(1)

    # Fixed global contrast range (prevents flickering)
    all_px = np.concatenate([f.ravel() for f in raw_frames])
    lo, hi = np.percentile(all_px, 5), np.percentile(all_px, 95)
    if hi - lo < 1.0:
        hi = lo + 1.0

    num_chars = len(ASCII_CHARS)
    ascii_frames = [
        (np.clip((f - lo) / (hi - lo), 0.0, 1.0) * (num_chars - 1)).astype(np.int32)
        for f in raw_frames
    ]
    return ascii_frames, rows


def main():
    video_path = sys.argv[1] if len(sys.argv) > 1 else VIDEO_PATH
    if not os.path.exists(video_path):
        print(f"Error: Video file '{video_path}' not found.")
        sys.exit(1)

    print("Loading and processing video frames...")
    ascii_frames, rows = load_video_frames(video_path, COLS)
    win_w, win_h = COLS * CELL_W, rows * CELL_H
    glyphs = build_glyph_atlas(ASCII_CHARS, CELL_W, CELL_H)

    # Prepare particles for scatter-to-eyes intro animation
    first_frame = ascii_frames[0]
    rs, cs = np.nonzero(first_frame > 0)
    char_ids = first_frame[rs, cs]
    target_x = (cs * CELL_W).astype(np.float32)
    target_y = (rs * CELL_H).astype(np.float32)
    rng = np.random.default_rng()
    start_x = rng.integers(-50, win_w + 50, size=len(rs)).astype(np.float32)
    start_y = rng.integers(-50, win_h + 50, size=len(rs)).astype(np.float32)

    win_name = "ASCII Eyes"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, win_w, win_h)
    print(f"Loaded {len(ascii_frames)} frames ({COLS}x{rows}). Press ESC or close the window to quit.")

    frame_delay = 1.0 / FPS
    start_time = time.perf_counter()
    frame_idx = 0

    while True:
        loop_start = time.perf_counter()
        elapsed = loop_start - start_time

        if elapsed < INTRO_DURATION:
            t = min(1.0, elapsed / INTRO_DURATION)
            ease = 1.0 - (1.0 - t) ** 3

            cur_x = (start_x + (target_x - start_x) * ease).astype(np.int32)
            cur_y = (start_y + (target_y - start_y) * ease).astype(np.int32)

            canvas = np.zeros((win_h, win_w), dtype=np.uint8)
            valid = (
                (cur_x >= 0) & (cur_x + CELL_W <= win_w)
                & (cur_y >= 0) & (cur_y + CELL_H <= win_h)
            )
            for x, y, cid in zip(
                cur_x[valid].tolist(),
                cur_y[valid].tolist(),
                char_ids[valid].tolist(),
            ):
                roi = canvas[y:y + CELL_H, x:x + CELL_W]
                np.maximum(roi, glyphs[cid], out=roi)
        else:
            current = ascii_frames[frame_idx]
            canvas = glyphs[current].transpose(0, 2, 1, 3).reshape(win_h, win_w)
            frame_idx = (frame_idx + 1) % len(ascii_frames)

        cv2.imshow(win_name, canvas)

        spent = time.perf_counter() - loop_start
        wait_ms = max(1, int((frame_delay - spent) * 1000))
        key = cv2.waitKey(wait_ms) & 0xFF
        if key == 27:  # ESC
            break
        if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
