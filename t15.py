#!/usr/bin/env python3
"""
t15.py

t14.py 等で抽出した人物PNG群から、

1. 各PNGを人物セグメンテーション
2. 元PNGから英語で「どんな人か + 何をしているか」をキャプション生成
3. その英語文を人物シルエット内部に繰り返し敷き詰める
4. 1 PNG = 1 frame
5. 1920x1080 / 30fps の1本のMP4として出力
6. 各frameに対応するCSVも出力

出力:
  t15_output/
    text_silhouettes.mp4
    captions.csv

CSV:
  frame,time_seconds,source_png,caption_en,segmentation_ok

依存:
  pip install ultralytics opencv-python numpy torch torchvision \
      transformers pillow tqdm

基本:
  python t15.py ./people_png -o ./t15_output

高速寄り:
  python t15.py ./people_png -o ./t15_output \
      --seg-size 320 \
      --seg-batch 32 \
      --caption-batch 16
"""

from __future__ import annotations

import argparse
import csv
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
            "Create a 30fps video where each human silhouette is filled "
            "with repeated English text describing appearance and action."
        )
    )

    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", type=Path, default=Path("t15_output"))

    p.add_argument("--fps", type=float, default=30.0)

    # segmentation
    p.add_argument("--seg-model", default="yolo26n-seg.pt")
    p.add_argument("--seg-size", type=int, default=320)
    p.add_argument("--seg-batch", type=int, default=32)
    p.add_argument("--seg-conf", type=float, default=0.15)
    p.add_argument("--mask-threshold", type=float, default=0.50)
    p.add_argument("--mask-dilate", type=int, default=1)

    # caption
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

    # typography
    p.add_argument("--font-size", type=int, default=30)
    p.add_argument("--line-gap", type=int, default=8)
    p.add_argument("--x-gap", type=int, default=20)
    p.add_argument(
        "--outline",
        action="store_true",
        help="Draw thin silhouette outline.",
    )

    p.add_argument("--device", default="auto")
    p.add_argument("--limit", type=int, default=None)

    p.add_argument("--video-name", default="text_silhouettes.mp4")
    p.add_argument("--csv-name", default="captions.csv")

    args = p.parse_args()

    if args.fps <= 0:
        p.error("--fps must be > 0")
    if args.seg_batch < 1:
        p.error("--seg-batch must be >= 1")
    if args.caption_batch < 1:
        p.error("--caption-batch must be >= 1")
    if args.font_size < 8:
        p.error("--font-size must be >= 8")
    if not 0 <= args.mask_threshold <= 1:
        p.error("--mask-threshold must be between 0 and 1")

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
            p
            for p in root.iterdir()
            if p.is_file()
            and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        ),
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

    scale = min(
        WIDTH / max(w, 1),
        HEIGHT / max(h, 1),
    )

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

    # Avoid making gender the key semantic label.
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

        # t14 output has intended person near frame center.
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

    return (
        mask >= threshold
    ).astype(np.uint8) * 255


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

        local_masks: list[Optional[np.ndarray]] = [
            None for _ in batch_paths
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

            for result, local_index in zip(results, valid_positions):
                mask = choose_person_mask(
                    result,
                    WIDTH,
                    HEIGHT,
                    args.mask_threshold,
                )

                if mask is not None and args.mask_dilate > 0:
                    size = args.mask_dilate * 2 + 1

                    kernel = np.ones(
                        (size, size),
                        dtype=np.uint8,
                    )

                    mask = cv2.dilate(
                        mask,
                        kernel,
                        iterations=1,
                    )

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


def build_text_texture(
    caption: str,
    font: ImageFont.ImageFont,
    font_size: int,
    line_gap: int,
    x_gap: int,
) -> np.ndarray:
    """
    Fill the whole frame with repeated caption text.
    Person mask clips it afterwards.
    """
    image = Image.new(
        "L",
        (WIDTH, HEIGHT),
        color=0,
    )

    draw = ImageDraw.Draw(image)

    text = caption.upper().strip()

    if not text:
        text = "A PERSON STANDING."

    bbox = draw.textbbox(
        (0, 0),
        text,
        font=font,
    )

    text_width = max(
        1,
        bbox[2] - bbox[0],
    )

    text_height = max(
        font_size,
        bbox[3] - bbox[1],
    )

    col_step = text_width + x_gap
    row_step = text_height + line_gap

    y = 0
    row = 0

    while y < HEIGHT:
        x = -(col_step // 2) if row % 2 else 0

        while x < WIDTH:
            draw.text(
                (x, y),
                text,
                font=font,
                fill=255,
            )
            x += col_step

        y += row_step
        row += 1

    return np.asarray(
        image,
        dtype=np.uint8,
    )


def make_frame(
    mask: Optional[np.ndarray],
    caption: str,
    font: ImageFont.ImageFont,
    args: argparse.Namespace,
) -> np.ndarray:
    frame = np.zeros(
        (HEIGHT, WIDTH, 3),
        dtype=np.uint8,
    )

    if mask is None:
        return frame

    texture = build_text_texture(
        caption=caption,
        font=font,
        font_size=args.font_size,
        line_gap=args.line_gap,
        x_gap=args.x_gap,
    )

    clipped = cv2.bitwise_and(
        texture,
        mask,
    )

    frame[:, :, 0] = clipped
    frame[:, :, 1] = clipped
    frame[:, :, 2] = clipped

    if args.outline:
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        cv2.drawContours(
            frame,
            contours,
            -1,
            (255, 255, 255),
            1,
        )

    return frame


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
            f"cannot create video: {path}"
        )

    return writer


def write_csv(
    path: Path,
    image_paths: list[Path],
    captions: list[str],
    masks: list[Optional[np.ndarray]],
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
                "segmentation_ok",
            ]
        )

        for frame_index, (
            image_path,
            caption,
            mask,
        ) in enumerate(
            zip(
                image_paths,
                captions,
                masks,
            )
        ):
            writer.writerow(
                [
                    frame_index,
                    f"{frame_index / fps:.6f}",
                    image_path.name,
                    caption,
                    1 if mask is not None else 0,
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

    print(f"[scan] found {len(paths)} image(s)")

    if not paths:
        return 0

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = resolve_device(
        args.device
    )

    print(f"[device] {device}")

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

    masks = generate_masks(
        paths=paths,
        model=seg_model,
        device=device,
        args=args,
    )

    font = get_font(
        args.font_size
    )

    video_path = (
        output_root
        / args.video_name
    )

    writer = create_writer(
        video_path,
        args.fps,
    )

    segmentation_ok = 0

    try:
        for mask, caption in tqdm(
            zip(masks, captions),
            total=len(paths),
            desc="render",
            unit="frame",
        ):
            frame = make_frame(
                mask=mask,
                caption=caption,
                font=font,
                args=args,
            )

            writer.write(frame)

            if mask is not None:
                segmentation_ok += 1

    finally:
        writer.release()

    csv_path = (
        output_root
        / args.csv_name
    )

    write_csv(
        path=csv_path,
        image_paths=paths,
        captions=captions,
        masks=masks,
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
