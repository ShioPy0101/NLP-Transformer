#!/usr/bin/env python3
"""
t18.py

t14系で抽出した人物PNG群を、
「輪郭に沿って英語キャプションの文字が流れる」映像へ変換する。

参考にした表現:
- grayscale
- blur
- threshold
- findContours(RETR_LIST, CHAIN_APPROX_NONE)
- contour の接線方向を atan2 で求める
- caption を文字ストリーム化
- spacing ごとに1文字ずつ輪郭上へ回転配置

入力:
  people_png/*.png

出力:
  t18_output/
    contour_typography.mp4
    captions.csv

仕様:
- 1 PNG = 1 frame
- 1920x1080
- 30fps
- 黒背景 / 白文字
- 各フレームのcaptionをCSVへ保存
- 元PNGがt14のような「黒背景 + 中央人物」であることを想定

依存:
  pip install opencv-python numpy torch torchvision transformers pillow tqdm

基本:
  python t18.py ./people_png -o ./t18_output

細かく密に:
  python t18.py ./people_png -o ./t18_output \
      --font-size 10 \
      --spacing 7 \
      --threshold 32 \
      --blur 3 \
      --min-contour-length 24

かなり細粒度:
  python t18.py ./people_png -o ./t18_output \
      --font-size 7 \
      --spacing 5 \
      --threshold 24 \
      --blur 3 \
      --min-contour-length 16
"""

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
        description=(
            "Render flat person PNGs as contour-following semantic typography."
        )
    )

    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", type=Path, default=Path("t18_output"))

    p.add_argument("--fps", type=float, default=30.0)

    # image processing
    p.add_argument("--threshold", type=int, default=32)
    p.add_argument("--blur", type=int, default=3)
    p.add_argument("--min-contour-length", type=float, default=24.0)

    # typography
    p.add_argument("--font", type=Path, default=None)
    p.add_argument("--font-size", type=int, default=9)
    p.add_argument("--spacing", type=float, default=7.0)
    p.add_argument(
        "--stream-separator",
        default=" · ",
        help='Caption word separator used in character stream (default: " · ")',
    )
    p.add_argument(
        "--max-contours",
        type=int,
        default=0,
        help="Maximum contours per frame; 0 = unlimited",
    )

    # caption
    p.add_argument(
        "--caption-model",
        default="Salesforce/blip-image-captioning-base",
    )
    p.add_argument("--caption-batch", type=int, default=12)
    p.add_argument("--caption-max-new-tokens", type=int, default=32)
    p.add_argument("--caption-prefix", default="a person")

    p.add_argument("--device", default="auto")
    p.add_argument("--limit", type=int)

    p.add_argument("--video-name", default="contour_typography.mp4")
    p.add_argument("--csv-name", default="captions.csv")

    args = p.parse_args()

    if not 0 <= args.threshold <= 255:
        p.error("--threshold must be 0..255")
    if args.blur < 0:
        p.error("--blur must be >= 0")
    if args.spacing <= 0:
        p.error("--spacing must be > 0")
    if args.font_size < 4:
        p.error("--font-size must be >= 4")
    if args.fps <= 0:
        p.error("--fps must be > 0")
    if args.caption_batch < 1:
        p.error("--caption-batch must be >= 1")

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
        [
            p
            for p in root.iterdir()
            if p.is_file() and p.suffix.lower() in exts
        ],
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
        text = re.sub(
            pattern,
            replacement,
            text,
            flags=re.IGNORECASE,
        )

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

    for start in tqdm(
        range(0, len(paths), args.caption_batch),
        desc="caption",
        unit="batch",
    ):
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


def draw_rotated_char(
    canvas: Image.Image,
    char: str,
    font: ImageFont.ImageFont,
    x: int,
    y: int,
    angle: float,
) -> None:
    """
    Render one character around its own center, then rotate it.
    """
    nominal_size = getattr(font, "size", 12)
    size = max(nominal_size * 5, 40)

    glyph = Image.new(
        "RGBA",
        (size, size),
        (0, 0, 0, 0),
    )

    draw = ImageDraw.Draw(glyph)

    bbox = draw.textbbox(
        (0, 0),
        char,
        font=font,
    )

    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]

    draw.text(
        (
            size // 2 - w // 2 - bbox[0],
            size // 2 - h // 2 - bbox[1],
        ),
        char,
        font=font,
        fill=(255, 255, 255, 255),
    )

    rotated = glyph.rotate(
        -angle,
        resample=Image.Resampling.BICUBIC,
        expand=True,
    )

    px = int(x - rotated.width // 2)
    py = int(y - rotated.height // 2)

    canvas.paste(
        rotated,
        (px, py),
        rotated,
    )


def build_text_stream(
    caption: str,
    separator: str,
) -> str:
    words = caption.strip().split()

    if not words:
        return "unknown · "

    return separator.join(words) + separator


def prepare_binary(
    frame: np.ndarray,
    threshold: int,
    blur: int,
) -> np.ndarray:
    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY,
    )

    if blur > 1:
        blur_size = blur

        if blur_size % 2 == 0:
            blur_size += 1

        gray = cv2.GaussianBlur(
            gray,
            (blur_size, blur_size),
            0,
        )

    _, binary = cv2.threshold(
        gray,
        threshold,
        255,
        cv2.THRESH_BINARY,
    )

    return binary


def render_contour_typography(
    frame: np.ndarray,
    caption: str,
    font: ImageFont.ImageFont,
    args: argparse.Namespace,
) -> np.ndarray:
    """
    Reference-style contour renderer:
    binary -> RETR_LIST contours -> tangent direction -> rotated characters.
    """
    height, width = frame.shape[:2]

    binary = prepare_binary(
        frame,
        threshold=args.threshold,
        blur=args.blur,
    )

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_NONE,
    )

    contours = sorted(
        contours,
        key=lambda c: cv2.arcLength(c, True),
        reverse=True,
    )

    if args.max_contours > 0:
        contours = contours[:args.max_contours]

    canvas = Image.new(
        "RGB",
        (width, height),
        "black",
    )

    stream = build_text_stream(
        caption,
        args.stream_separator,
    )

    if not stream.strip():
        stream = "unknown · "

    char_index = 0

    for contour in contours:
        contour_length = cv2.arcLength(
            contour,
            True,
        )

        if contour_length < args.min_contour_length:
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

            segment_length = math.hypot(
                dx,
                dy,
            )

            accumulated += segment_length

            if accumulated < args.spacing:
                continue

            accumulated = 0.0

            angle = math.degrees(
                math.atan2(
                    dy,
                    dx,
                )
            )

            char = stream[
                char_index % len(stream)
            ]

            char_index += 1

            draw_rotated_char(
                canvas=canvas,
                char=char,
                font=font,
                x=int(x2),
                y=int(y2),
                angle=angle,
            )

    return cv2.cvtColor(
        np.asarray(canvas),
        cv2.COLOR_RGB2BGR,
    )


def create_writer(
    path: Path,
    fps: float,
) -> cv2.VideoWriter:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (WIDTH, HEIGHT),
    )

    if not writer.isOpened():
        raise RuntimeError(
            f"cannot create output video: {path}"
        )

    return writer


def write_csv(
    path: Path,
    image_paths: list[Path],
    captions: list[str],
    fps: float,
) -> None:
    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        writer = csv.writer(f)

        writer.writerow(
            [
                "frame",
                "time_seconds",
                "source_png",
                "caption_en",
            ]
        )

        for frame_index, (
            image_path,
            caption,
        ) in enumerate(
            zip(
                image_paths,
                captions,
            )
        ):
            writer.writerow(
                [
                    frame_index,
                    f"{frame_index / fps:.6f}",
                    image_path.name,
                    caption,
                ]
            )


def main() -> int:
    args = parse_args()

    input_root = args.input.expanduser()
    output_root = args.output.expanduser()

    try:
        paths = find_images(input_root)
    except Exception as exc:
        print(
            f"[error] {exc}",
            file=sys.stderr,
        )
        return 1

    if args.limit is not None:
        paths = paths[:args.limit]

    print(
        f"[scan] found {len(paths)} image(s)"
    )

    if not paths:
        return 0

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = resolve_device(
        args.device
    )

    caption_generator = CaptionGenerator(
        model_name=args.caption_model,
        device=device,
    )

    captions = generate_all_captions(
        paths=paths,
        generator=caption_generator,
        args=args,
    )

    del caption_generator

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    font = resolve_font(
        args.font,
        args.font_size,
    )

    video_path = (
        output_root
        / args.video_name
    )

    csv_path = (
        output_root
        / args.csv_name
    )

    writer = create_writer(
        video_path,
        args.fps,
    )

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
                frame = np.zeros(
                    (HEIGHT, WIDTH, 3),
                    dtype=np.uint8,
                )

            frame = fit_to_canvas(
                frame
            )

            rendered = render_contour_typography(
                frame=frame,
                caption=caption,
                font=font,
                args=args,
            )

            writer.write(
                rendered
            )

            rendered_frames += 1

    finally:
        writer.release()

    write_csv(
        path=csv_path,
        image_paths=paths,
        captions=captions,
        fps=args.fps,
    )

    print()
    print(
        "[done] "
        f"frames={rendered_frames} "
        f"fps={args.fps:.2f}"
    )
    print(f"[video] {video_path}")
    print(f"[csv]   {csv_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())