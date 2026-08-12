#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
from transformers import BlipForConditionalGeneration, BlipProcessor

WIDTH = 1920
HEIGHT = 1080

def parse_args():
    p = argparse.ArgumentParser(description="Contour + fill typography for person PNGs.")
    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", type=Path, default=Path("t19_output"))
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--threshold", type=int, default=28)
    p.add_argument("--blur", type=int, default=3)
    p.add_argument("--foreground-threshold", type=int, default=8)
    p.add_argument("--mask-close", type=int, default=2)
    p.add_argument("--mask-open", type=int, default=1)
    p.add_argument("--min-contour-length", type=float, default=20.0)
    p.add_argument("--border-margin", type=int, default=12)
    p.add_argument("--max-contour-area-ratio", type=float, default=0.80)
    p.add_argument("--retrieval-mode", choices=["list", "tree", "external"], default="list")
    p.add_argument("--font", type=Path, default=None)
    p.add_argument("--font-size", type=int, default=8)
    p.add_argument("--spacing", type=float, default=6.0)
    p.add_argument("--stream-separator", default=" · ")
    p.add_argument("--max-contours", type=int, default=0)
    p.add_argument("--fill-step", type=int, default=8)
    p.add_argument("--fill-mask-ratio", type=float, default=0.55)
    p.add_argument("--fill-gradient-threshold", type=float, default=6.0)
    p.add_argument("--fill-brightness", type=int, default=180)
    p.add_argument("--contour-brightness", type=int, default=255)
    p.add_argument("--caption-model", default="Salesforce/blip-image-captioning-base")
    p.add_argument("--caption-batch", type=int, default=12)
    p.add_argument("--caption-max-new-tokens", type=int, default=32)
    p.add_argument("--caption-prefix", default="a person")
    p.add_argument("--device", default="auto")
    p.add_argument("--limit", type=int)
    p.add_argument("--video-name", default="filled_typography.mp4")
    p.add_argument("--csv-name", default="captions.csv")
    args = p.parse_args()
    return args

def resolve_device(requested: str) -> str:
    return requested if requested != "auto" else ("cuda:0" if torch.cuda.is_available() else "cpu")

def find_images(root: Path) -> list[Path]:
    root = root.expanduser()
    if not root.exists():
        raise FileNotFoundError(f"input does not exist: {root}")
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    if root.is_file():
        if root.suffix.lower() not in exts:
            raise ValueError(f"unsupported image: {root}")
        return [root]
    return sorted([p for p in root.iterdir() if p.is_file() and p.suffix.lower() in exts], key=lambda p: p.name.lower())

def read_bgr(path: Path) -> Optional[np.ndarray]:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None

def fit_to_canvas(frame: np.ndarray) -> np.ndarray:
    if frame.shape[:2] == (HEIGHT, WIDTH):
        return frame
    h, w = frame.shape[:2]
    scale = min(WIDTH / max(1, w), HEIGHT / max(1, h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    x = (WIDTH - nw) // 2
    y = (HEIGHT - nh) // 2
    canvas[y:y+nh, x:x+nw] = resized
    return canvas

def normalize_caption(text: str) -> str:
    text = re.sub(r"\s+", " ", text.strip())
    for pattern, replacement in [
        (r"\ba man\b", "a person"), (r"\ba woman\b", "a person"),
        (r"\ba boy\b", "a person"), (r"\ba girl\b", "a person"),
        (r"\bman\b", "person"), (r"\bwoman\b", "person"),
        (r"\bboy\b", "person"), (r"\bgirl\b", "person"),
    ]:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    if not text:
        text = "a person standing"
    if not text.endswith((".", "!", "?")):
        text += "."
    return text

class CaptionGenerator:
    def __init__(self, model_name: str, device: str):
        print(f"[caption] loading: {model_name}")
        print(f"[device] {device}")
        self.device = device
        self.processor = BlipProcessor.from_pretrained(model_name)
        dtype = torch.float16 if device != "cpu" else torch.float32
        self.model = BlipForConditionalGeneration.from_pretrained(model_name, torch_dtype=dtype)
        self.model.to(device)
        self.model.eval()

    @torch.inference_mode()
    def generate_batch(self, paths: list[Path], prefix: str, max_new_tokens: int) -> list[str]:
        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(image.convert("RGB").copy())
        prompts = [prefix for _ in images]
        inputs = self.processor(images=images, text=prompts, return_tensors="pt", padding=True)
        moved = {}
        for key, value in inputs.items():
            value = value.to(self.device)
            if key == "pixel_values" and self.device != "cpu":
                value = value.half()
            moved[key] = value
        generated = self.model.generate(**moved, max_new_tokens=max_new_tokens, num_beams=1, do_sample=False)
        decoded = self.processor.batch_decode(generated, skip_special_tokens=True)
        return [normalize_caption(t) for t in decoded]

def generate_all_captions(paths, generator, args):
    captions = []
    for start in tqdm(range(0, len(paths), args.caption_batch), desc="caption", unit="batch"):
        batch = paths[start:start + args.caption_batch]
        captions.extend(generator.generate_batch(batch, prefix=args.caption_prefix, max_new_tokens=args.caption_max_new_tokens))
    return captions

def resolve_font(path: Optional[Path], size: int):
    if path is not None:
        return ImageFont.truetype(str(path), size)
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationMono-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()

def build_text_stream(caption: str, separator: str) -> str:
    words = caption.strip().split()
    return (separator.join(words) + separator) if words else "unknown · "

def draw_rotated_char(canvas: Image.Image, char: str, font, x: int, y: int, angle: float, brightness: int):
    nominal_size = getattr(font, "size", 12)
    size = max(nominal_size * 5, 40)
    glyph = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(glyph)
    bbox = draw.textbbox((0, 0), char, font=font)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    val = int(np.clip(brightness, 0, 255))
    draw.text((size // 2 - w // 2 - bbox[0], size // 2 - h // 2 - bbox[1]), char, font=font, fill=(val, val, val, 255))
    rotated = glyph.rotate(-angle, resample=Image.Resampling.BICUBIC, expand=True)
    px = int(x - rotated.width // 2)
    py = int(y - rotated.height // 2)
    canvas.paste(rotated, (px, py), rotated)

def prepare_subject_mask(frame: np.ndarray, foreground_threshold: int, mask_close: int, mask_open: int) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mask = (gray > foreground_threshold).astype(np.uint8) * 255
    if mask_close > 0:
        k = mask_close * 2 + 1
        kernel = np.ones((k, k), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    if mask_open > 0:
        k = mask_open * 2 + 1
        kernel = np.ones((k, k), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels > 1:
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = np.where(labels == largest_label, 255, 0).astype(np.uint8)
    return mask

def prepare_binary_inside_subject(frame: np.ndarray, subject_mask: np.ndarray, threshold: int, blur: int) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if blur > 1:
        blur_size = blur if blur % 2 == 1 else blur + 1
        gray = cv2.GaussianBlur(gray, (blur_size, blur_size), 0)
    masked_gray = cv2.bitwise_and(gray, gray, mask=subject_mask)
    _, binary = cv2.threshold(masked_gray, threshold, 255, cv2.THRESH_BINARY)
    return cv2.bitwise_and(binary, subject_mask)

def compute_gradient_fields(frame: np.ndarray):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    angle = cv2.phase(gx, gy, angleInDegrees=True)
    return gray, magnitude, angle

def get_retrieval_mode(name: str) -> int:
    return cv2.RETR_EXTERNAL if name == "external" else (cv2.RETR_TREE if name == "tree" else cv2.RETR_LIST)

def contour_touches_border(contour, width: int, height: int, border_margin: int) -> bool:
    x, y, w, h = cv2.boundingRect(contour)
    return x <= border_margin or y <= border_margin or x + w >= width - border_margin or y + h >= height - border_margin

def local_cell_stats(magnitude, angle, mask, x0, y0, x1, y1):
    region_mask = mask[y0:y1, x0:x1] > 0
    if region_mask.size == 0 or not np.any(region_mask):
        return 0.0, 0.0, 0.0
    mag_roi = magnitude[y0:y1, x0:x1][region_mask]
    angle_roi = angle[y0:y1, x0:x1][region_mask]
    mean_mag = float(np.mean(mag_roi))
    if mean_mag <= 1e-6:
        return mean_mag, 0.0, float(np.mean(region_mask))
    radians = np.deg2rad(angle_roi)
    sx = float(np.mean(np.cos(radians) * mag_roi))
    sy = float(np.mean(np.sin(radians) * mag_roi))
    theta = math.degrees(math.atan2(sy, sx)) if abs(sx) + abs(sy) > 1e-9 else 0.0
    return mean_mag, theta, float(np.mean(mask[y0:y1, x0:x1] > 0))

def render_frame(frame: np.ndarray, caption: str, font, args) -> np.ndarray:
    height, width = frame.shape[:2]
    frame_area = float(width * height)
    subject_mask = prepare_subject_mask(frame, args.foreground_threshold, args.mask_close, args.mask_open)
    if int((subject_mask > 0).sum()) == 0:
        return np.zeros((height, width, 3), dtype=np.uint8)

    binary = prepare_binary_inside_subject(frame, subject_mask, args.threshold, args.blur)
    gray, magnitude, grad_angle = compute_gradient_fields(frame)

    contours, _ = cv2.findContours(binary, get_retrieval_mode(args.retrieval_mode), cv2.CHAIN_APPROX_NONE)
    contours = sorted(contours, key=lambda c: cv2.arcLength(c, True), reverse=True)
    if args.max_contours > 0:
        contours = contours[:args.max_contours]

    canvas = Image.new("RGB", (width, height), "black")
    stream = build_text_stream(caption, args.stream_separator)
    char_index = 0

    # contour layer
    for contour in contours:
        contour_length = cv2.arcLength(contour, True)
        if contour_length < args.min_contour_length:
            continue
        contour_area = abs(cv2.contourArea(contour))
        if contour_area > frame_area * args.max_contour_area_ratio:
            continue
        if contour_touches_border(contour, width, height, args.border_margin):
            continue
        points = contour[:, 0, :]
        if len(points) < 2:
            continue
        accumulated = 0.0
        for i in range(1, len(points)):
            x1, y1 = points[i - 1]
            x2, y2 = points[i]
            dx = float(x2 - x1)
            dy = float(y2 - y1)
            segment_length = math.hypot(dx, dy)
            accumulated += segment_length
            if accumulated < args.spacing:
                continue
            accumulated = 0.0
            angle = math.degrees(math.atan2(dy, dx))
            char = stream[char_index % len(stream)]
            char_index += 1
            draw_rotated_char(canvas, char, font, int(x2), int(y2), angle, args.contour_brightness)

    # fill layer
    step = args.fill_step
    for y0 in range(0, height, step):
        y1 = min(height, y0 + step)
        for x0 in range(0, width, step):
            x1 = min(width, x0 + step)
            mean_mag, theta, mask_ratio = local_cell_stats(magnitude, grad_angle, subject_mask, x0, y0, x1, y1)
            if mask_ratio < args.fill_mask_ratio:
                continue
            angle = (theta + 90.0) % 180.0 if mean_mag >= args.fill_gradient_threshold else 0.0
            char = stream[char_index % len(stream)]
            char_index += 1
            region = gray[y0:y1, x0:x1]
            active = subject_mask[y0:y1, x0:x1] > 0
            luma = float(np.mean(region[active])) if np.any(active) else 0.0
            brightness = int(np.clip(args.fill_brightness * (0.65 + 0.35 * (luma / 255.0)), 40, 255))
            cx = (x0 + x1) // 2
            cy = (y0 + y1) // 2
            draw_rotated_char(canvas, char, font, cx, cy, angle, brightness)

    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)

def create_writer(path: Path, fps: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError(f"cannot create output video: {path}")
    return writer

def write_csv(path: Path, image_paths: list[Path], captions: list[str], fps: float):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "time_seconds", "source_png", "caption_en"])
        for frame_index, (image_path, caption) in enumerate(zip(image_paths, captions)):
            writer.writerow([frame_index, f"{frame_index / fps:.6f}", image_path.name, caption])

def main() -> int:
    args = parse_args()
    input_root = args.input.expanduser()
    output_root = args.output.expanduser()
    try:
        paths = find_images(input_root)
    except Exception as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    if args.limit is not None:
        paths = paths[:args.limit]
    print(f"[scan] found {len(paths)} image(s)")
    if not paths:
        return 0
    output_root.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    caption_generator = CaptionGenerator(args.caption_model, device)
    captions = generate_all_captions(paths, caption_generator, args)
    del caption_generator
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    font = resolve_font(args.font, args.font_size)
    video_path = output_root / args.video_name
    csv_path = output_root / args.csv_name
    writer = create_writer(video_path, args.fps)

    rendered_frames = 0
    try:
        for path, caption in tqdm(zip(paths, captions), total=len(paths), desc="render", unit="frame"):
            frame = read_bgr(path)
            if frame is None:
                frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
            frame = fit_to_canvas(frame)
            rendered = render_frame(frame, caption, font, args)
            writer.write(rendered)
            rendered_frames += 1
    finally:
        writer.release()

    write_csv(csv_path, paths, captions, args.fps)
    print()
    print(f"[done] frames={rendered_frames} fps={args.fps:.2f}")
    print(f"[video] {video_path}")
    print(f"[csv]   {csv_path}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())