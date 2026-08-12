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

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fill a person mask with text without clipping glyphs."
    )
    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", type=Path, default=Path("t20_output"))
    p.add_argument("--fps", type=float, default=30.0)

    p.add_argument("--foreground-threshold", type=int, default=8)
    p.add_argument("--mask-close", type=int, default=2)
    p.add_argument("--mask-open", type=int, default=1)
    p.add_argument(
        "--keep-largest-component",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    p.add_argument("--font", type=Path, default=None)
    p.add_argument("--font-size", type=int, default=8)
    p.add_argument("--fill-step", type=int, default=8)
    p.add_argument("--mask-ratio", type=float, default=0.45)
    p.add_argument(
        "--angle-mode",
        choices=["horizontal", "gradient"],
        default="gradient",
    )
    p.add_argument("--angle-quantize", type=float, default=15.0)
    p.add_argument(
        "--stream-mode",
        choices=["char", "word2", "word3"],
        default="char",
    )
    p.add_argument("--brightness", type=int, default=220)
    p.add_argument("--luma-modulation", type=float, default=0.25)
    p.add_argument("--outline", action="store_true")

    p.add_argument("--caption-model", default="Salesforce/blip-image-captioning-base")
    p.add_argument("--caption-batch", type=int, default=12)
    p.add_argument("--caption-max-new-tokens", type=int, default=32)
    p.add_argument("--caption-prefix", default="a person")

    p.add_argument("--device", default="auto")
    p.add_argument("--limit", type=int)

    p.add_argument("--video-name", default="mask_fill_typography.mp4")
    p.add_argument("--csv-name", default="captions.csv")
    args = p.parse_args()

    if args.fps <= 0:
        p.error("--fps must be > 0")
    if not 0 <= args.foreground_threshold <= 255:
        p.error("--foreground-threshold must be 0..255")
    if args.font_size < 4:
        p.error("--font-size must be >= 4")
    if args.fill_step < 2:
        p.error("--fill-step must be >= 2")
    if not 0 <= args.mask_ratio <= 1:
        p.error("--mask-ratio must be between 0 and 1")
    if args.caption_batch < 1:
        p.error("--caption-batch must be >= 1")
    if args.angle_quantize < 0:
        p.error("--angle-quantize must be >= 0")

    return args

def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    return "cuda:0" if torch.cuda.is_available() else "cpu"

def find_images(root: Path) -> list[Path]:
    root = root.expanduser()
    if not root.exists():
        raise FileNotFoundError(f"input does not exist: {root}")

    exts = {".png", ".jpg", ".jpeg", ".webp"}
    if root.is_file():
        if root.suffix.lower() not in exts:
            raise ValueError(f"unsupported image: {root}")
        return [root]

    return sorted(
        [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in exts],
        key=lambda p: p.name.lower(),
    )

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

    resized = cv2.resize(
        frame,
        (nw, nh),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )

    canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    x = (WIDTH - nw) // 2
    y = (HEIGHT - nh) // 2
    canvas[y:y + nh, x:x + nw] = resized
    return canvas

def normalize_caption(text: str) -> str:
    text = re.sub(r"\s+", " ", text.strip())
    replacements = [
        (r"\ba man\b", "a person"),
        (r"\ba woman\b", "a person"),
        (r"\ba boy\b", "a person"),
        (r"\ba girl\b", "a person"),
        (r"\bman\b", "person"),
        (r"\bwoman\b", "person"),
        (r"\bboy\b", "person"),
        (r"\bgirl\b", "person"),
    ]
    for pattern, replacement in replacements:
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
        self.model = BlipForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=dtype,
        )
        self.model.to(device)
        self.model.eval()

    @torch.inference_mode()
    def generate_batch(
        self,
        paths: list[Path],
        prefix: str,
        max_new_tokens: int,
    ) -> list[str]:
        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(image.convert("RGB").copy())

        prompts = [prefix for _ in images]
        inputs = self.processor(
            images=images,
            text=prompts,
            return_tensors="pt",
            padding=True,
        )

        moved = {}
        for key, value in inputs.items():
            value = value.to(self.device)
            if key == "pixel_values" and self.device != "cpu":
                value = value.half()
            moved[key] = value

        generated = self.model.generate(
            **moved,
            max_new_tokens=max_new_tokens,
            num_beams=1,
            do_sample=False,
        )
        decoded = self.processor.batch_decode(
            generated,
            skip_special_tokens=True,
        )
        return [normalize_caption(text) for text in decoded]

def generate_all_captions(
    paths: list[Path],
    generator: CaptionGenerator,
    args: argparse.Namespace,
) -> list[str]:
    captions = []
    for start in tqdm(range(0, len(paths), args.caption_batch), desc="caption", unit="batch"):
        batch = paths[start:start + args.caption_batch]
        captions.extend(
            generator.generate_batch(
                batch,
                prefix=args.caption_prefix,
                max_new_tokens=args.caption_max_new_tokens,
            )
        )
    return captions

def resolve_font(path: Optional[Path], size: int) -> ImageFont.ImageFont:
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

def build_text_stream(caption: str) -> str:
    text = re.sub(r"[^A-Za-z0-9]+", "", caption.upper())
    return text if text else "PERSONSTANDING"

def prepare_subject_mask(
    frame: np.ndarray,
    foreground_threshold: int,
    mask_close: int,
    mask_open: int,
    keep_largest_component: bool,
) -> np.ndarray:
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

    if keep_largest_component:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num_labels > 1:
            largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            mask = np.where(labels == largest_label, 255, 0).astype(np.uint8)

    return mask

def compute_gradient_fields(frame: np.ndarray):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    angle = cv2.phase(gx, gy, angleInDegrees=True)
    return gray, magnitude, angle

def cell_stats(
    gray: np.ndarray,
    magnitude: np.ndarray,
    angle: np.ndarray,
    mask: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
):
    region_mask = mask[y0:y1, x0:x1] > 0
    if region_mask.size == 0:
        return 0.0, 0.0, 0.0, 0.0

    mask_ratio = float(np.mean(region_mask))
    if not np.any(region_mask):
        return mask_ratio, 0.0, 0.0, 0.0

    g = gray[y0:y1, x0:x1][region_mask]
    m = magnitude[y0:y1, x0:x1][region_mask]
    a = angle[y0:y1, x0:x1][region_mask]

    mean_luma = float(np.mean(g))
    mean_mag = float(np.mean(m))

    if mean_mag <= 1e-6:
        return mask_ratio, mean_luma, mean_mag, 0.0

    radians = np.deg2rad(a)
    sx = float(np.mean(np.cos(radians) * m))
    sy = float(np.mean(np.sin(radians) * m))
    theta = math.degrees(math.atan2(sy, sx)) if abs(sx) + abs(sy) > 1e-9 else 0.0
    return mask_ratio, mean_luma, mean_mag, theta

def quantize_angle(angle: float, step: float) -> float:
    if step <= 0:
        return angle
    return round(angle / step) * step

def draw_rotated_text(
    canvas: Image.Image,
    text: str,
    font: ImageFont.ImageFont,
    x: int,
    y: int,
    angle: float,
    brightness: int,
) -> None:
    nominal_size = getattr(font, "size", 12)
    size = max(nominal_size * 8, 64)
    glyph = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(glyph)

    bbox = draw.textbbox((0, 0), text, font=font)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]

    val = int(np.clip(brightness, 0, 255))
    draw.text(
        (
            size // 2 - w // 2 - bbox[0],
            size // 2 - h // 2 - bbox[1],
        ),
        text,
        font=font,
        fill=(val, val, val, 255),
    )

    rotated = glyph.rotate(
        -angle,
        resample=Image.Resampling.BICUBIC,
        expand=True,
    )

    px = int(x - rotated.width // 2)
    py = int(y - rotated.height // 2)
    canvas.paste(rotated, (px, py), rotated)

def next_token(stream: str, pos: int, mode: str):
    n = 1 if mode == "char" else (2 if mode == "word2" else 3)
    chars = [stream[(pos + i) % len(stream)] for i in range(n)]
    return "".join(chars), pos + n

def render_frame(
    frame: np.ndarray,
    caption: str,
    font: ImageFont.ImageFont,
    args: argparse.Namespace,
) -> np.ndarray:
    subject_mask = prepare_subject_mask(
        frame=frame,
        foreground_threshold=args.foreground_threshold,
        mask_close=args.mask_close,
        mask_open=args.mask_open,
        keep_largest_component=args.keep_largest_component,
    )

    if int((subject_mask > 0).sum()) == 0:
        return np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

    gray, magnitude, grad_angle = compute_gradient_fields(frame)
    stream = build_text_stream(caption)
    pos = 0

    canvas = Image.new("RGB", (WIDTH, HEIGHT), "black")
    step = args.fill_step

    for y0 in range(0, HEIGHT, step):
        y1 = min(HEIGHT, y0 + step)
        for x0 in range(0, WIDTH, step):
            x1 = min(WIDTH, x0 + step)

            mask_ratio, luma, mean_mag, theta = cell_stats(
                gray=gray,
                magnitude=magnitude,
                angle=grad_angle,
                mask=subject_mask,
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
            )

            if mask_ratio < args.mask_ratio:
                continue

            token, pos = next_token(stream, pos, args.stream_mode)

            if args.angle_mode == "gradient" and mean_mag > 1e-6:
                angle = (theta + 90.0) % 180.0
            else:
                angle = 0.0

            angle = quantize_angle(angle, args.angle_quantize)

            brightness = int(
                np.clip(
                    args.brightness * (
                        (1.0 - args.luma_modulation)
                        + args.luma_modulation * (luma / 255.0)
                    ),
                    40,
                    255,
                )
            )

            cx = (x0 + x1) // 2
            cy = (y0 + y1) // 2

            draw_rotated_text(
                canvas=canvas,
                text=token,
                font=font,
                x=cx,
                y=cy,
                angle=angle,
                brightness=brightness,
            )

    result = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)

    if args.outline:
        contours, _ = cv2.findContours(subject_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(result, contours, -1, (255, 255, 255), 1)

    return result

def create_writer(path: Path, fps: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (WIDTH, HEIGHT),
    )
    if not writer.isOpened():
        raise RuntimeError(f"cannot create output video: {path}")
    return writer

def write_csv(path: Path, image_paths: list[Path], captions: list[str], fps: float):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "time_seconds", "source_png", "caption_en"])
        for frame_index, (image_path, caption) in enumerate(zip(image_paths, captions)):
            writer.writerow([
                frame_index,
                f"{frame_index / fps:.6f}",
                image_path.name,
                caption,
            ])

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
        for path, caption in tqdm(
            zip(paths, captions),
            total=len(paths),
            desc="render",
            unit="frame",
        ):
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