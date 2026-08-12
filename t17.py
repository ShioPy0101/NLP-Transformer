#!/usr/bin/env python3
"""
t17.py

t14系で抽出した人物PNG群から、
HOG/gradient ベースの micro-typography 人物映像を生成する。

狙い:
- 単なる silhouette clipping ではない
- ランダムな単語スタンプでもない
- 人物画像をセル分割し、
  各セルの勾配方向・勾配強度・輝度に応じて
  caption 由来の小さな文字列を配置する
- 文字自体が人物の輪郭・服の皺・内部構造を構成する

出力:
  t17_output/
    hog_text.mp4
    captions.csv

CSV:
  frame,time_seconds,source_png,caption_en,mask_method

依存:
  pip install ultralytics opencv-python numpy torch torchvision \
      transformers pillow tqdm

基本:
  python t17.py ./people_png -o ./t17_output

test.mp4 寄りの細かい見た目:
  python t17.py ./people_png -o ./t17_output \
      --cell-size 10 \
      --font-size 7 \
      --chars-per-cell 2 \
      --min-gradient 10 \
      --interior-density 0.35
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
            "Render each person as HOG/gradient-driven micro typography "
            "and concatenate one PNG per video frame."
        )
    )

    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", type=Path, default=Path("t17_output"))
    p.add_argument("--fps", type=float, default=30.0)

    # segmentation
    p.add_argument("--seg-model", default="yolo26n-seg.pt")
    p.add_argument("--seg-size", type=int, default=320)
    p.add_argument("--seg-batch", type=int, default=16)
    p.add_argument("--seg-conf", type=float, default=0.15)
    p.add_argument("--mask-threshold", type=float, default=0.50)
    p.add_argument("--fallback-threshold", type=int, default=8)
    p.add_argument("--mask-erode", type=int, default=0)

    # caption
    p.add_argument(
        "--caption-model",
        default="Salesforce/blip-image-captioning-base",
    )
    p.add_argument("--caption-batch", type=int, default=12)
    p.add_argument("--caption-max-new-tokens", type=int, default=32)
    p.add_argument("--caption-prefix", default="a person")

    # HOG-like text field
    p.add_argument(
        "--cell-size",
        type=int,
        default=10,
        help="Cell size in pixels (default: 10)",
    )
    p.add_argument(
        "--font-size",
        type=int,
        default=7,
        help="Micro text font size (default: 7)",
    )
    p.add_argument(
        "--chars-per-cell",
        type=int,
        default=2,
        help="Characters consumed per active cell (default: 2)",
    )
    p.add_argument(
        "--min-gradient",
        type=float,
        default=12.0,
        help="Minimum gradient magnitude for edge-like cells (default: 12)",
    )
    p.add_argument(
        "--interior-density",
        type=float,
        default=0.30,
        help=(
            "Fraction of low-gradient interior cells retained "
            "(default: 0.30)"
        ),
    )
    p.add_argument(
        "--max-angle-step",
        type=float,
        default=15.0,
        help=(
            "Quantize text rotation to this many degrees. "
            "0 disables quantization (default: 15)"
        ),
    )
    p.add_argument(
        "--edge-weight",
        type=float,
        default=1.0,
        help="Relative brightness for high-gradient cells (default: 1.0)",
    )
    p.add_argument(
        "--interior-weight",
        type=float,
        default=0.55,
        help="Relative brightness for interior cells (default: 0.55)",
    )
    p.add_argument(
        "--luma-weight",
        type=float,
        default=0.35,
        help=(
            "How much source luminance affects text brightness "
            "(default: 0.35)"
        ),
    )

    p.add_argument("--invert", action="store_true")
    p.add_argument("--outline", action="store_true")

    p.add_argument("--device", default="auto")
    p.add_argument("--limit", type=int)

    p.add_argument("--video-name", default="hog_text.mp4")
    p.add_argument("--csv-name", default="captions.csv")

    args = p.parse_args()

    if args.fps <= 0:
        p.error("--fps must be > 0")
    if args.cell_size < 4:
        p.error("--cell-size must be >= 4")
    if args.font_size < 4:
        p.error("--font-size must be >= 4")
    if args.chars_per_cell < 1:
        p.error("--chars-per-cell must be >= 1")
    if not 0.0 <= args.interior_density <= 1.0:
        p.error("--interior-density must be between 0 and 1")
    if args.seg_batch < 1:
        p.error("--seg-batch must be >= 1")
    if args.caption_batch < 1:
        p.error("--caption-batch must be >= 1")

    return args


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def find_images(root: Path) -> list[Path]:
    root = root.expanduser()

    if not root.exists():
        raise FileNotFoundError(f"input does not exist: {root}")

    extensions = {".png", ".jpg", ".jpeg", ".webp"}

    if root.is_file():
        if root.suffix.lower() not in extensions:
            raise ValueError(f"unsupported image: {root}")
        return [root]

    return sorted(
        [
            p for p in root.iterdir()
            if p.is_file() and p.suffix.lower() in extensions
        ],
        key=lambda p: p.name.lower(),
    )


def read_bgr(path: Path) -> Optional[np.ndarray]:
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
        if raw.size == 0:
            return None
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)
    except Exception:
        return None


def fit_to_canvas(image: np.ndarray) -> np.ndarray:
    if image.shape[:2] == (HEIGHT, WIDTH):
        return image

    h, w = image.shape[:2]
    scale = min(WIDTH / max(1, w), HEIGHT / max(1, h))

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


def text_stream(caption: str) -> str:
    """
    Make a continuous text stream for micro-typography.
    Spaces are removed so the stream feels more like a texture.
    """
    text = re.sub(r"[^A-Za-z0-9]+", "", caption.upper())

    if not text:
        text = "PERSONSTANDING"

    return text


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
                images.append(
                    image.convert("RGB").copy()
                )

        prompts = [
            args.caption_prefix
            for _ in images
        ]

        inputs = processor(
            images=images,
            text=prompts,
            return_tensors="pt",
            padding=True,
        )

        moved = {}

        for key, value in inputs.items():
            value = value.to(device)

            if key == "pixel_values" and device != "cpu":
                value = value.half()

            moved[key] = value

        with torch.inference_mode():
            generated = model.generate(
                **moved,
                max_new_tokens=args.caption_max_new_tokens,
                num_beams=1,
                do_sample=False,
            )

        decoded = processor.batch_decode(
            generated,
            skip_special_tokens=True,
        )

        captions.extend(
            normalize_caption(text)
            for text in decoded
        )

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

        center_distance = (
            np.hypot(cx - image_cx, cy - image_cy)
            / diag
        )

        score = area_ratio * 5.0 - center_distance
        candidates.append((score, index))

    if not candidates:
        return None

    _, best_index = max(
        candidates,
        key=lambda x: x[0],
    )

    mask = masks[best_index]

    mask = cv2.resize(
        mask,
        (width, height),
        interpolation=cv2.INTER_LINEAR,
    )

    return (
        mask >= threshold
    ).astype(np.uint8) * 255


def simple_foreground_mask(
    image: np.ndarray,
    threshold: int,
) -> Optional[np.ndarray]:
    """
    Fallback for t14 output: black canvas + centered person crop.
    """
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY,
    )

    mask = (
        gray > threshold
    ).astype(np.uint8) * 255

    if int((mask > 0).sum()) < 100:
        return None

    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8,
    )

    if n > 1:
        largest = 1 + np.argmax(
            stats[1:, cv2.CC_STAT_AREA]
        )
        mask = np.where(
            labels == largest,
            255,
            0,
        ).astype(np.uint8)

    kernel = np.ones((3, 3), dtype=np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2,
    )

    return mask


def generate_masks(
    paths: list[Path],
    model: YOLO,
    device: str,
    args: argparse.Namespace,
) -> tuple[list[Optional[np.ndarray]], list[str]]:
    masks: list[Optional[np.ndarray]] = []
    methods: list[str] = []

    for start in tqdm(
        range(0, len(paths), args.seg_batch),
        desc="segment",
        unit="batch",
    ):
        batch_paths = paths[
            start:start + args.seg_batch
        ]

        frames = []
        valid_positions = []

        local_frames: list[Optional[np.ndarray]] = [
            None for _ in batch_paths
        ]

        for i, path in enumerate(batch_paths):
            frame = read_bgr(path)

            if frame is None:
                continue

            frame = fit_to_canvas(frame)

            local_frames[i] = frame
            frames.append(frame)
            valid_positions.append(i)

        local_masks: list[Optional[np.ndarray]] = [
            None for _ in batch_paths
        ]
        local_methods = [
            "none" for _ in batch_paths
        ]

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

            for result, local_index in zip(
                results,
                valid_positions,
            ):
                mask = choose_person_mask(
                    result,
                    WIDTH,
                    HEIGHT,
                    args.mask_threshold,
                )

                if (
                    mask is not None
                    and args.mask_erode > 0
                ):
                    size = (
                        args.mask_erode * 2 + 1
                    )
                    kernel = np.ones(
                        (size, size),
                        dtype=np.uint8,
                    )
                    mask = cv2.erode(
                        mask,
                        kernel,
                        iterations=1,
                    )

                local_masks[local_index] = mask

                if mask is not None:
                    local_methods[local_index] = "seg"

        for i, frame in enumerate(local_frames):
            if (
                local_masks[i] is None
                and frame is not None
            ):
                mask = simple_foreground_mask(
                    frame,
                    args.fallback_threshold,
                )

                if mask is not None:
                    local_masks[i] = mask
                    local_methods[i] = "fallback"

        masks.extend(local_masks)
        methods.extend(local_methods)

    return masks, methods


def get_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationMono-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]

    for candidate in candidates:
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(
                    candidate,
                    size=size,
                )
            except Exception:
                pass

    return ImageFont.load_default()


def compute_fields(
    image: np.ndarray,
    mask: np.ndarray,
):
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY,
    )

    gray = cv2.GaussianBlur(
        gray,
        (3, 3),
        0,
    )

    gx = cv2.Sobel(
        gray,
        cv2.CV_32F,
        1,
        0,
        ksize=3,
    )

    gy = cv2.Sobel(
        gray,
        cv2.CV_32F,
        0,
        1,
        ksize=3,
    )

    magnitude = cv2.magnitude(gx, gy)
    angle = cv2.phase(
        gx,
        gy,
        angleInDegrees=True,
    )

    return gray, magnitude, angle


def sample_cell_stats(
    array: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    mask: Optional[np.ndarray] = None,
) -> float:
    roi = array[y0:y1, x0:x1]

    if roi.size == 0:
        return 0.0

    if mask is None:
        return float(np.mean(roi))

    m = mask[y0:y1, x0:x1] > 0

    if not np.any(m):
        return 0.0

    return float(np.mean(roi[m]))


def circular_mean_angle(
    angle_deg: np.ndarray,
    magnitude: np.ndarray,
    mask: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> float:
    a = angle_deg[y0:y1, x0:x1]
    m = magnitude[y0:y1, x0:x1]
    mk = mask[y0:y1, x0:x1] > 0

    if a.size == 0 or not np.any(mk):
        return 0.0

    a = a[mk]
    m = m[mk]

    if np.all(m <= 1e-6):
        return 0.0

    radians = np.deg2rad(a)

    sx = float(
        np.sum(
            np.cos(radians) * m
        )
    )
    sy = float(
        np.sum(
            np.sin(radians) * m
        )
    )

    if (
        abs(sx) < 1e-9
        and abs(sy) < 1e-9
    ):
        return 0.0

    return math.degrees(
        math.atan2(sy, sx)
    ) % 180.0


def quantize_angle(
    angle: float,
    step: float,
) -> float:
    if step <= 0:
        return angle

    return (
        round(angle / step)
        * step
    )


def draw_text_patch(
    canvas: Image.Image,
    center_x: int,
    center_y: int,
    text: str,
    angle: float,
    font: ImageFont.ImageFont,
    brightness: int,
) -> None:
    temp = Image.new(
        "L",
        (1, 1),
        0,
    )
    d = ImageDraw.Draw(temp)

    bbox = d.textbbox(
        (0, 0),
        text,
        font=font,
    )

    tw = max(
        1,
        bbox[2] - bbox[0],
    )
    th = max(
        1,
        bbox[3] - bbox[1],
    )

    patch = Image.new(
        "L",
        (tw + 4, th + 4),
        0,
    )

    draw = ImageDraw.Draw(patch)

    draw.text(
        (
            2 - bbox[0],
            2 - bbox[1],
        ),
        text,
        font=font,
        fill=int(
            np.clip(
                brightness,
                0,
                255,
            )
        ),
    )

    rotated = patch.rotate(
        angle,
        resample=Image.BICUBIC,
        expand=True,
    )

    x = int(
        center_x - rotated.width / 2
    )
    y = int(
        center_y - rotated.height / 2
    )

    canvas.paste(
        rotated,
        (x, y),
        rotated,
    )


def make_hog_text_frame(
    image: np.ndarray,
    mask: Optional[np.ndarray],
    caption: str,
    args: argparse.Namespace,
    frame_index: int,
) -> np.ndarray:
    background_value = (
        255 if args.invert else 0
    )

    foreground_sign = (
        -1 if args.invert else 1
    )

    frame = np.full(
        (HEIGHT, WIDTH),
        background_value,
        dtype=np.uint8,
    )

    if mask is None:
        return cv2.cvtColor(
            frame,
            cv2.COLOR_GRAY2BGR,
        )

    gray, magnitude, angle = compute_fields(
        image,
        mask,
    )

    stream = text_stream(
        caption
    )

    stream_pos = (
        frame_index * 7
    ) % len(stream)

    font = get_font(
        args.font_size
    )

    pil_canvas = Image.fromarray(
        frame,
        mode="L",
    )

    rng = np.random.default_rng(
        1000 + frame_index
    )

    cell = args.cell_size

    for y0 in range(
        0,
        HEIGHT,
        cell,
    ):
        y1 = min(
            HEIGHT,
            y0 + cell,
        )

        for x0 in range(
            0,
            WIDTH,
            cell,
        ):
            x1 = min(
                WIDTH,
                x0 + cell,
            )

            mask_ratio = (
                np.mean(
                    mask[y0:y1, x0:x1] > 0
                )
            )

            if mask_ratio < 0.22:
                continue

            mag = sample_cell_stats(
                magnitude,
                x0,
                y0,
                x1,
                y1,
                mask,
            )

            luma = sample_cell_stats(
                gray,
                x0,
                y0,
                x1,
                y1,
                mask,
            )

            is_edge_like = (
                mag >= args.min_gradient
            )

            if not is_edge_like:
                # deterministic sparse interior field
                if (
                    rng.random()
                    > args.interior_density
                ):
                    continue

            theta = circular_mean_angle(
                angle,
                magnitude,
                mask,
                x0,
                y0,
                x1,
                y1,
            )

            # Text follows the tangent rather than gradient normal.
            theta = (
                theta + 90.0
            ) % 180.0

            theta = quantize_angle(
                theta,
                args.max_angle_step,
            )

            chars = []

            for _ in range(
                args.chars_per_cell
            ):
                chars.append(
                    stream[
                        stream_pos
                        % len(stream)
                    ]
                )
                stream_pos += 1

            text = "".join(chars)

            if is_edge_like:
                grad_norm = min(
                    1.0,
                    mag / 100.0,
                )

                base = (
                    90
                    + int(
                        165
                        * grad_norm
                        * args.edge_weight
                    )
                )
            else:
                base = int(
                    255
                    * args.interior_weight
                )

            luma_factor = (
                1.0
                - args.luma_weight
                + args.luma_weight
                * (luma / 255.0)
            )

            brightness = int(
                np.clip(
                    base * luma_factor,
                    20,
                    255,
                )
            )

            if args.invert:
                brightness = (
                    255 - brightness
                )

            cx = (
                x0 + x1
            ) // 2

            cy = (
                y0 + y1
            ) // 2

            draw_text_patch(
                canvas=pil_canvas,
                center_x=cx,
                center_y=cy,
                text=text,
                angle=theta,
                font=font,
                brightness=brightness,
            )

    result = np.asarray(
        pil_canvas,
        dtype=np.uint8,
    )

    if args.outline:
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        outline_value = (
            0 if args.invert else 255
        )

        cv2.drawContours(
            result,
            contours,
            -1,
            outline_value,
            1,
        )

    return cv2.cvtColor(
        result,
        cv2.COLOR_GRAY2BGR,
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
        cv2.VideoWriter_fourcc(
            *"mp4v"
        ),
        fps,
        (WIDTH, HEIGHT),
    )

    if not writer.isOpened():
        raise RuntimeError(
            f"cannot create video: {path}"
        )

    return writer


def write_csv(
    path: Path,
    image_paths: list[Path],
    captions: list[str],
    methods: list[str],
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
                "mask_method",
            ]
        )

        for frame_index, (
            image_path,
            caption,
            method,
        ) in enumerate(
            zip(
                image_paths,
                captions,
                methods,
            )
        ):
            writer.writerow(
                [
                    frame_index,
                    f"{frame_index / fps:.6f}",
                    image_path.name,
                    caption,
                    method,
                ]
            )


def main() -> int:
    args = parse_args()

    input_root = args.input.expanduser()
    output_root = args.output.expanduser()

    try:
        paths = find_images(
            input_root
        )
    except Exception as exc:
        print(
            f"[error] {exc}",
            file=sys.stderr,
        )
        return 1

    if args.limit is not None:
        paths = paths[
            :args.limit
        ]

    print(
        f"[scan] found "
        f"{len(paths)} image(s)"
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

    print(
        f"[device] {device}"
    )

    print(
        f"[caption] loading: "
        f"{args.caption_model}"
    )

    processor, caption_model = load_caption_model(
        args.caption_model,
        device,
    )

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

    print(
        f"[segment] loading: "
        f"{args.seg_model}"
    )

    seg_model = YOLO(
        args.seg_model
    )

    masks, methods = generate_masks(
        paths=paths,
        model=seg_model,
        device=device,
        args=args,
    )

    images = []

    for path in tqdm(
        paths,
        desc="load",
        unit="img",
    ):
        image = read_bgr(
            path
        )

        if image is None:
            image = np.zeros(
                (HEIGHT, WIDTH, 3),
                dtype=np.uint8,
            )

        images.append(
            fit_to_canvas(
                image
            )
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

    try:
        for frame_index, (
            image,
            mask,
            caption,
        ) in enumerate(
            tqdm(
                zip(
                    images,
                    masks,
                    captions,
                ),
                total=len(paths),
                desc="render",
                unit="frame",
            )
        ):
            frame = make_hog_text_frame(
                image=image,
                mask=mask,
                caption=caption,
                args=args,
                frame_index=frame_index,
            )

            writer.write(
                frame
            )

    finally:
        writer.release()

    write_csv(
        path=csv_path,
        image_paths=paths,
        captions=captions,
        methods=methods,
        fps=args.fps,
    )

    print()
    print(
        "[done] "
        f"frames={len(paths)} "
        f"fps={args.fps:.2f}"
    )

    print(
        f"[video] {video_path}"
    )
    print(
        f"[csv]   {csv_path}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())