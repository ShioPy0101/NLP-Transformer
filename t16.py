#!/usr/bin/env python3
"""
t16.py

t14.py などで抽出した人物PNG群から、
「文字粒子で人物形状を再構成する」1本の動画を生成する。

特徴:
- 1 PNG = 1 frame
- 1920x1080 / 30fps
- 黒背景
- YOLO Segmentation で人物マスクを抽出
- BLIP で英語キャプション生成
- グラデーション/エッジ方向を計算
- キャプション内の単語を多数の小さいテキスト粒子として配置
- 各粒子は局所勾配に応じて回転
- 人物の輪郭・内部構造に沿って文字が分布
- CSV に frame 対応の caption を出力

出力:
  t16_output/
    text_particles.mp4
    captions.csv

CSV:
  frame,time_seconds,source_png,caption_en,segmentation_ok,text_particles

依存:
  pip install ultralytics opencv-python numpy torch torchvision \
      transformers pillow tqdm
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
from ultralytics import YOLO


WIDTH = 1920
HEIGHT = 1080
PERSON_CLASS_ID = 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Create a text-particle person video from extracted people PNGs."
        )
    )

    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", type=Path, default=Path("t16_output"))

    p.add_argument("--fps", type=float, default=30.0)

    # Segmentation
    p.add_argument("--seg-model", default="yolo26n-seg.pt")
    p.add_argument("--seg-size", type=int, default=320)
    p.add_argument("--seg-batch", type=int, default=32)
    p.add_argument("--seg-conf", type=float, default=0.15)
    p.add_argument("--mask-threshold", type=float, default=0.50)
    p.add_argument("--mask-dilate", type=int, default=1)

    # Caption
    p.add_argument(
        "--caption-model",
        default="Salesforce/blip-image-captioning-base",
    )
    p.add_argument("--caption-batch", type=int, default=16)
    p.add_argument("--caption-max-new-tokens", type=int, default=36)
    p.add_argument(
        "--caption-prefix",
        default="a person",
        help='Conditional BLIP prefix (default: "a person")',
    )

    # Rendering
    p.add_argument("--font-min", type=int, default=10)
    p.add_argument("--font-max", type=int, default=24)
    p.add_argument(
        "--sample-step",
        type=int,
        default=9,
        help="Grid step for candidate text particle positions",
    )
    p.add_argument(
        "--edge-threshold",
        type=float,
        default=22.0,
        help="Minimum gradient magnitude for edge candidates",
    )
    p.add_argument(
        "--interior-ratio",
        type=float,
        default=0.18,
        help=(
            "Extra random interior text ratio relative to edge particle count "
            "(default: 0.18)"
        ),
    )
    p.add_argument(
        "--jitter",
        type=float,
        default=3.0,
        help="Random position jitter in pixels",
    )
    p.add_argument(
        "--angle-jitter",
        type=float,
        default=10.0,
        help="Random angle jitter in degrees",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    p.add_argument(
        "--outline",
        action="store_true",
        help="Draw a thin person contour outline",
    )

    p.add_argument("--device", default="auto")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--video-name", default="text_particles.mp4")
    p.add_argument("--csv-name", default="captions.csv")

    args = p.parse_args()

    if args.fps <= 0:
        p.error("--fps must be > 0")
    if args.seg_batch < 1:
        p.error("--seg-batch must be >= 1")
    if args.caption_batch < 1:
        p.error("--caption-batch must be >= 1")
    if args.sample_step < 2:
        p.error("--sample-step must be >= 2")
    if args.font_min < 6 or args.font_max < args.font_min:
        p.error("--font-min/font-max values are invalid")
    if not 0 <= args.mask_threshold <= 1:
        p.error("--mask-threshold must be between 0 and 1")
    if args.interior_ratio < 0:
        p.error("--interior-ratio must be >= 0")

    return args


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def find_images(root: Path) -> list[Path]:
    root = root.expanduser()

    if not root.exists():
        raise FileNotFoundError(f"input does not exist: {root}")

    if root.is_file():
        if root.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            raise ValueError(f"unsupported image: {root}")
        return [root]

    return sorted(
        (
            p for p in root.iterdir()
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        ),
        key=lambda p: p.name.lower(),
    )


def read_bgr(path: Path) -> Optional[np.ndarray]:
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
        if raw.size == 0:
            return None
        image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        return image
    except Exception:
        return None


def fit_to_canvas(image: np.ndarray) -> np.ndarray:
    if image.shape[:2] == (HEIGHT, WIDTH):
        return image

    h, w = image.shape[:2]
    scale = min(WIDTH / max(w, 1), HEIGHT / max(h, 1))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))

    resized = cv2.resize(
        image,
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


def tokenize_caption(text: str) -> list[str]:
    tokens = re.findall(r"[A-Za-z']+", text.upper())
    tokens = [token for token in tokens if len(token) >= 2]
    if not tokens:
        tokens = ["PERSON", "STANDING"]
    return tokens


def load_caption_model(model_name: str, device: str):
    processor = BlipProcessor.from_pretrained(model_name)
    dtype = torch.float16 if device != "cpu" else torch.float32
    model = BlipForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=dtype,
    )
    model.to(device)
    model.eval()
    return processor, model


def generate_captions(
    paths: list[Path],
    processor: BlipProcessor,
    model: BlipForConditionalGeneration,
    device: str,
    args: argparse.Namespace,
) -> list[str]:
    captions: list[str] = []

    for start in tqdm(
        range(0, len(paths), args.caption_batch),
        desc="caption",
        unit="batch",
    ):
        batch_paths = paths[start:start + args.caption_batch]
        images: list[Image.Image] = []

        for path in batch_paths:
            with Image.open(path) as image:
                images.append(image.convert("RGB").copy())

        prompts = [args.caption_prefix for _ in images]

        inputs = processor(
            images=images,
            text=prompts,
            return_tensors="pt",
            padding=True,
        )

        prepared = {}
        for key, value in inputs.items():
            value = value.to(device)
            if key == "pixel_values" and device != "cpu":
                value = value.half()
            prepared[key] = value

        with torch.inference_mode():
            generated = model.generate(
                **prepared,
                max_new_tokens=args.caption_max_new_tokens,
                num_beams=1,
                do_sample=False,
            )

        decoded = processor.batch_decode(
            generated,
            skip_special_tokens=True,
        )

        captions.extend(normalize_caption(text) for text in decoded)

    return captions


def choose_person_mask(
    result,
    width: int,
    height: int,
    threshold: float,
) -> Optional[np.ndarray]:
    if (
        result.boxes is None
        or result.masks is None
        or len(result.boxes) == 0
    ):
        return None

    boxes = result.boxes.xyxy.detach().cpu().numpy()
    classes = result.boxes.cls.detach().cpu().numpy().astype(int)
    masks = result.masks.data.detach().cpu().numpy()

    image_cx = width * 0.5
    image_cy = height * 0.5
    diag = max(1.0, float(np.hypot(width, height)))

    candidates = []

    for index, (box, cls_id) in enumerate(zip(boxes, classes)):
        if cls_id != PERSON_CLASS_ID:
            continue

        x1, y1, x2, y2 = map(float, box)
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5

        area_ratio = (
            max(0.0, x2 - x1)
            * max(0.0, y2 - y1)
            / max(1.0, width * height)
        )
        center_distance = np.hypot(cx - image_cx, cy - image_cy) / diag
        score = area_ratio * 5.0 - center_distance
        candidates.append((score, index))

    if not candidates:
        return None

    _, best_index = max(candidates, key=lambda x: x[0])
    mask = masks[best_index]

    mask = cv2.resize(
        mask,
        (width, height),
        interpolation=cv2.INTER_LINEAR,
    )

    return (mask >= threshold).astype(np.uint8) * 255


def generate_masks(
    paths: list[Path],
    model: YOLO,
    device: str,
    args: argparse.Namespace,
) -> list[Optional[np.ndarray]]:
    masks: list[Optional[np.ndarray]] = []

    for start in tqdm(
        range(0, len(paths), args.seg_batch),
        desc="segment",
        unit="batch",
    ):
        batch_paths = paths[start:start + args.seg_batch]

        frames: list[np.ndarray] = []
        valid_positions: list[int] = []

        for local_index, path in enumerate(batch_paths):
            frame = read_bgr(path)
            if frame is None:
                continue
            frame = fit_to_canvas(frame)
            frames.append(frame)
            valid_positions.append(local_index)

        local_masks: list[Optional[np.ndarray]] = [None for _ in batch_paths]

        if frames:
            kwargs = dict(
                source=frames,
                classes=[PERSON_CLASS_ID],
                imgsz=args.seg_size,
                conf=args.seg_conf,
                device=device,
                batch=len(frames),
                verbose=False,
            )

            if device != "cpu":
                kwargs["quantize"] = 16

            results = model.predict(**kwargs)

            for result, local_index in zip(results, valid_positions):
                mask = choose_person_mask(
                    result,
                    WIDTH,
                    HEIGHT,
                    args.mask_threshold,
                )

                if mask is not None and args.mask_dilate > 0:
                    size = args.mask_dilate * 2 + 1
                    kernel = np.ones((size, size), dtype=np.uint8)
                    mask = cv2.dilate(mask, kernel, iterations=1)

                local_masks[local_index] = mask

        masks.extend(local_masks)

    return masks


def get_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ]

    for candidate in candidates:
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                pass

    return ImageFont.load_default()


def render_rotated_text(
    canvas: np.ndarray,
    text: str,
    center_x: float,
    center_y: float,
    angle_deg: float,
    font: ImageFont.ImageFont,
) -> None:
    tmp = Image.new("L", (1, 1), 0)
    draw = ImageDraw.Draw(tmp)
    bbox = draw.textbbox((0, 0), text, font=font)

    text_w = max(1, bbox[2] - bbox[0])
    text_h = max(1, bbox[3] - bbox[1])

    pad = 6
    text_img = Image.new("L", (text_w + pad * 2, text_h + pad * 2), 0)
    draw = ImageDraw.Draw(text_img)
    draw.text(
        (pad - bbox[0], pad - bbox[1]),
        text,
        font=font,
        fill=255,
    )

    rotated = text_img.rotate(
        angle_deg,
        expand=True,
        resample=Image.Resampling.BICUBIC,
    )

    arr = np.asarray(rotated, dtype=np.uint8)
    h, w = arr.shape[:2]

    x0 = int(round(center_x - w / 2))
    y0 = int(round(center_y - h / 2))
    x1 = x0 + w
    y1 = y0 + h

    if x1 <= 0 or y1 <= 0 or x0 >= WIDTH or y0 >= HEIGHT:
        return

    src_x0 = max(0, -x0)
    src_y0 = max(0, -y0)
    src_x1 = w - max(0, x1 - WIDTH)
    src_y1 = h - max(0, y1 - HEIGHT)

    dst_x0 = max(0, x0)
    dst_y0 = max(0, y0)
    dst_x1 = dst_x0 + (src_x1 - src_x0)
    dst_y1 = dst_y0 + (src_y1 - src_y0)

    if src_x1 <= src_x0 or src_y1 <= src_y0:
        return

    region = arr[src_y0:src_y1, src_x0:src_x1]
    target = canvas[dst_y0:dst_y1, dst_x0:dst_x1]

    np.maximum(target, region, out=target)


def build_particle_canvas(
    image_bgr: np.ndarray,
    mask: Optional[np.ndarray],
    caption: str,
    rng: np.random.Generator,
    font_cache: dict[int, ImageFont.ImageFont],
    args: argparse.Namespace,
) -> tuple[np.ndarray, int]:
    canvas_gray = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)

    if mask is None:
        return cv2.cvtColor(canvas_gray, cv2.COLOR_GRAY2BGR), 0

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (0, 0), 1.0)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    magnitude = cv2.magnitude(gx, gy)
    angle = cv2.phase(gx, gy, angleInDegrees=True)

    tokens = tokenize_caption(caption)
    token_index = 0
    particle_count = 0

    ys = np.arange(args.sample_step // 2, HEIGHT, args.sample_step)
    xs = np.arange(args.sample_step // 2, WIDTH, args.sample_step)

    edge_positions: list[tuple[int, int]] = []

    # Edge-guided text particles.
    for y in ys:
        for x in xs:
            if mask[y, x] == 0:
                continue

            mag = float(magnitude[y, x])

            if mag < args.edge_threshold:
                continue

            edge_positions.append((x, y))

    # Sort stronger edges first for denser structure.
    edge_positions.sort(
        key=lambda p: float(magnitude[p[1], p[0]]),
        reverse=True,
    )

    for x, y in edge_positions:
        mag = float(magnitude[y, x])
        theta = float(angle[y, x]) + 90.0

        # Small jitter avoids overly regular appearance.
        px = float(x) + float(rng.uniform(-args.jitter, args.jitter))
        py = float(y) + float(rng.uniform(-args.jitter, args.jitter))
        theta += float(rng.uniform(-args.angle_jitter, args.angle_jitter))

        norm_mag = min(1.0, mag / 150.0)
        font_size = int(
            round(
                args.font_min
                + (args.font_max - args.font_min) * norm_mag
            )
        )
        font_size = max(args.font_min, min(args.font_max, font_size))

        if font_size not in font_cache:
            font_cache[font_size] = get_font(font_size)

        token = tokens[token_index % len(tokens)]
        token_index += 1

        render_rotated_text(
            canvas_gray,
            token,
            px,
            py,
            theta,
            font_cache[font_size],
        )
        particle_count += 1

    # Add a few interior particles so large flat clothing areas are not empty.
    interior_ys, interior_xs = np.where(mask > 0)
    if len(interior_xs) > 0 and args.interior_ratio > 0:
        interior_count = int(round(len(edge_positions) * args.interior_ratio))
        interior_count = max(0, interior_count)

        if interior_count > 0:
            choices = rng.choice(
                len(interior_xs),
                size=min(interior_count, len(interior_xs)),
                replace=False,
            )

            for idx in choices:
                x = int(interior_xs[idx])
                y = int(interior_ys[idx])

                px = float(x) + float(rng.uniform(-args.jitter, args.jitter))
                py = float(y) + float(rng.uniform(-args.jitter, args.jitter))

                local_angle = float(angle[y, x]) + 90.0
                local_angle += float(rng.uniform(-20.0, 20.0))

                font_size = int(round((args.font_min + args.font_max) * 0.5))
                if font_size not in font_cache:
                    font_cache[font_size] = get_font(font_size)

                token = tokens[token_index % len(tokens)]
                token_index += 1

                render_rotated_text(
                    canvas_gray,
                    token,
                    px,
                    py,
                    local_angle,
                    font_cache[font_size],
                )
                particle_count += 1

    frame = cv2.cvtColor(canvas_gray, cv2.COLOR_GRAY2BGR)

    if args.outline:
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(frame, contours, -1, (255, 255, 255), 1)

    return frame, particle_count


def create_writer(path: Path, fps: float) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (WIDTH, HEIGHT),
    )

    if not writer.isOpened():
        raise RuntimeError(f"cannot create video: {path}")

    return writer


def write_csv(
    path: Path,
    image_paths: list[Path],
    captions: list[str],
    masks: list[Optional[np.ndarray]],
    particle_counts: list[int],
    fps: float,
) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "frame",
                "time_seconds",
                "source_png",
                "caption_en",
                "segmentation_ok",
                "text_particles",
            ]
        )

        for frame_index, (image_path, caption, mask, particle_count) in enumerate(
            zip(image_paths, captions, masks, particle_counts)
        ):
            writer.writerow(
                [
                    frame_index,
                    f"{frame_index / fps:.6f}",
                    image_path.name,
                    caption,
                    1 if mask is not None else 0,
                    particle_count,
                ]
            )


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
    print(f"[device] {device}")

    print(f"[caption] loading: {args.caption_model}")
    processor, caption_model = load_caption_model(args.caption_model, device)

    captions = generate_captions(
        paths=paths,
        processor=processor,
        model=caption_model,
        device=device,
        args=args,
    )

    del caption_model
    if device != "cpu":
        torch.cuda.empty_cache()

    print(f"[segment] loading: {args.seg_model}")
    seg_model = YOLO(args.seg_model)

    masks = generate_masks(
        paths=paths,
        model=seg_model,
        device=device,
        args=args,
    )

    video_path = output_root / args.video_name
    csv_path = output_root / args.csv_name

    writer = create_writer(video_path, args.fps)

    rng = np.random.default_rng(args.seed)
    font_cache: dict[int, ImageFont.ImageFont] = {}
    particle_counts: list[int] = []
    segmentation_ok = 0

    try:
        for path, mask, caption in tqdm(
            zip(paths, masks, captions),
            total=len(paths),
            desc="render",
            unit="frame",
        ):
            image = read_bgr(path)
            if image is None:
                image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
            else:
                image = fit_to_canvas(image)

            frame, particle_count = build_particle_canvas(
                image_bgr=image,
                mask=mask,
                caption=caption,
                rng=rng,
                font_cache=font_cache,
                args=args,
            )

            writer.write(frame)
            particle_counts.append(particle_count)

            if mask is not None:
                segmentation_ok += 1

    finally:
        writer.release()

    write_csv(
        path=csv_path,
        image_paths=paths,
        captions=captions,
        masks=masks,
        particle_counts=particle_counts,
        fps=args.fps,
    )

    print()
    print(
        "[done] "
        f"frames={len(paths)} "
        f"segmentation_ok={segmentation_ok} "
        f"fps={args.fps:.2f}"
    )
    print(f"[video] {video_path}")
    print(f"[csv]   {csv_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())