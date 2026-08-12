#!/usr/bin/env python3
"""
t21.py

t14等で生成した「人物bboxを1920x1080中央に置いたPNG」群から、
YOLO Segmentationで実際の人物領域を取得し、
その人物マスク内部に文字を配置して30fps動画を生成する。

重要:
- 元PNGのbbox内には背景が含まれるため、輝度thresholdで人物マスクを作らない。
- YOLO Segmentationの person mask を使う。
- maskは「文字を置く位置の判定」にだけ使う。
- 描画した文字自体をmaskでクリッピングしない。
- したがって文字の端が人物輪郭から少しはみ出すことは意図した挙動。

出力:
  t21_output/
    person_text_fill.mp4
    captions.csv

基本:
  python t21.py ./people_png -o ./t21_output

まず5枚だけ:
  python t21.py ./people_png -o ./t21_sample --limit 5

密度高め:
  python t21.py ./people_png -o ./t21_output \
      --font-size 7 \
      --fill-step 7 \
      --mask-ratio 0.55

より細かく:
  python t21.py ./people_png -o ./t21_output \
      --font-size 6 \
      --fill-step 5 \
      --mask-ratio 0.45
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
        description="Fill YOLO person masks with semantic text without glyph clipping."
    )

    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", type=Path, default=Path("t21_output"))
    p.add_argument("--fps", type=float, default=30.0)

    # segmentation
    p.add_argument("--seg-model", default="yolo26n-seg.pt")
    p.add_argument("--seg-size", type=int, default=640)
    p.add_argument("--seg-batch", type=int, default=8)
    p.add_argument("--seg-conf", type=float, default=0.15)
    p.add_argument("--mask-threshold", type=float, default=0.45)
    p.add_argument(
        "--mask-erode",
        type=int,
        default=1,
        help=(
            "Erode person mask before placement so full glyphs remain "
            "closer to the person shape. 0 disables. Default: 1"
        ),
    )

    # typography
    p.add_argument("--font", type=Path, default=None)
    p.add_argument("--font-size", type=int, default=7)
    p.add_argument(
        "--fill-step",
        type=int,
        default=7,
        help="Pixel spacing between text-placement cells (default: 7)",
    )
    p.add_argument(
        "--mask-ratio",
        type=float,
        default=0.55,
        help=(
            "Required person-mask occupancy of a cell. "
            "Lower values fill closer to the edge. Default: 0.55"
        ),
    )
    p.add_argument(
        "--stream-mode",
        choices=["char", "pair", "triple"],
        default="char",
    )
    p.add_argument(
        "--angle-mode",
        choices=["horizontal", "gradient"],
        default="gradient",
    )
    p.add_argument("--angle-quantize", type=float, default=15.0)
    p.add_argument("--brightness", type=int, default=230)
    p.add_argument("--luma-modulation", type=float, default=0.20)
    p.add_argument("--outline", action="store_true")

    # caption
    p.add_argument(
        "--caption-model",
        default="Salesforce/blip-image-captioning-base",
    )
    p.add_argument("--caption-batch", type=int, default=12)
    p.add_argument("--caption-max-new-tokens", type=int, default=36)
    p.add_argument(
        "--caption-prefix",
        default="a person",
    )

    p.add_argument("--device", default="auto")
    p.add_argument("--limit", type=int)

    p.add_argument("--video-name", default="person_text_fill.mp4")
    p.add_argument("--csv-name", default="captions.csv")

    args = p.parse_args()

    if args.fps <= 0:
        p.error("--fps must be > 0")
    if args.seg_batch < 1:
        p.error("--seg-batch must be >= 1")
    if args.caption_batch < 1:
        p.error("--caption-batch must be >= 1")
    if args.seg_size < 64:
        p.error("--seg-size must be >= 64")
    if args.font_size < 4:
        p.error("--font-size must be >= 4")
    if args.fill_step < 2:
        p.error("--fill-step must be >= 2")
    if not 0.0 <= args.mask_ratio <= 1.0:
        p.error("--mask-ratio must be 0..1")
    if not 0.0 <= args.mask_threshold <= 1.0:
        p.error("--mask-threshold must be 0..1")

    return args


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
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
            path
            for path in root.iterdir()
            if path.is_file() and path.suffix.lower() in extensions
        ],
        key=lambda path: path.name.lower(),
    )


def read_bgr(path: Path) -> Optional[np.ndarray]:
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
        if raw.size == 0:
            return None
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)
    except Exception:
        return None


def fit_to_canvas(frame: np.ndarray) -> np.ndarray:
    if frame.shape[:2] == (HEIGHT, WIDTH):
        return frame

    h, w = frame.shape[:2]

    scale = min(
        WIDTH / max(1, w),
        HEIGHT / max(1, h),
    )

    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))

    resized = cv2.resize(
        frame,
        (nw, nh),
        interpolation=(
            cv2.INTER_AREA
            if scale < 1
            else cv2.INTER_LINEAR
        ),
    )

    canvas = np.zeros(
        (HEIGHT, WIDTH, 3),
        dtype=np.uint8,
    )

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
    def __init__(
        self,
        model_name: str,
        device: str,
    ):
        print(f"[caption] loading: {model_name}")

        self.device = device

        self.processor = BlipProcessor.from_pretrained(
            model_name
        )

        dtype = (
            torch.float16
            if device != "cpu"
            else torch.float32
        )

        self.model = (
            BlipForConditionalGeneration
            .from_pretrained(
                model_name,
                torch_dtype=dtype,
            )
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
                images.append(
                    image.convert("RGB").copy()
                )

        inputs = self.processor(
            images=images,
            text=[prefix for _ in images],
            return_tensors="pt",
            padding=True,
        )

        moved = {}

        for key, value in inputs.items():
            value = value.to(self.device)

            if (
                key == "pixel_values"
                and self.device != "cpu"
            ):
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

        return [
            normalize_caption(text)
            for text in decoded
        ]


def generate_captions(
    paths: list[Path],
    generator: CaptionGenerator,
    args: argparse.Namespace,
) -> list[str]:
    captions: list[str] = []

    for start in tqdm(
        range(0, len(paths), args.caption_batch),
        desc="caption",
        unit="batch",
    ):
        batch = paths[
            start:start + args.caption_batch
        ]

        captions.extend(
            generator.generate_batch(
                batch,
                prefix=args.caption_prefix,
                max_new_tokens=(
                    args.caption_max_new_tokens
                ),
            )
        )

    return captions


def choose_center_person_mask(
    result,
    threshold: float,
) -> Optional[np.ndarray]:
    """
    Select the person instance that most plausibly corresponds to
    the centered subject produced by t14.
    """
    if (
        result.boxes is None
        or result.masks is None
        or len(result.boxes) == 0
    ):
        return None

    boxes = (
        result.boxes.xyxy
        .detach()
        .cpu()
        .numpy()
    )

    classes = (
        result.boxes.cls
        .detach()
        .cpu()
        .numpy()
        .astype(int)
    )

    confidences = (
        result.boxes.conf
        .detach()
        .cpu()
        .numpy()
    )

    masks = (
        result.masks.data
        .detach()
        .cpu()
        .numpy()
    )

    frame_cx = WIDTH / 2.0
    frame_cy = HEIGHT / 2.0
    frame_diag = math.hypot(WIDTH, HEIGHT)

    best_index = None
    best_score = -1e9

    for i, cls_id in enumerate(classes):
        if cls_id != PERSON_CLASS_ID:
            continue

        x1, y1, x2, y2 = map(
            float,
            boxes[i],
        )

        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0

        box_area = (
            max(0.0, x2 - x1)
            * max(0.0, y2 - y1)
        )

        area_ratio = (
            box_area
            / (WIDTH * HEIGHT)
        )

        center_distance = (
            math.hypot(
                cx - frame_cx,
                cy - frame_cy,
            )
            / frame_diag
        )

        score = (
            float(confidences[i]) * 2.0
            + area_ratio * 6.0
            - center_distance * 3.0
        )

        if score > best_score:
            best_score = score
            best_index = i

    if best_index is None:
        return None

    mask = masks[best_index]

    mask = cv2.resize(
        mask,
        (WIDTH, HEIGHT),
        interpolation=cv2.INTER_LINEAR,
    )

    mask = (
        mask >= threshold
    ).astype(np.uint8) * 255

    return mask


def generate_masks(
    paths: list[Path],
    model: YOLO,
    device: str,
    args: argparse.Namespace,
) -> list[Optional[np.ndarray]]:
    all_masks: list[Optional[np.ndarray]] = []

    for start in tqdm(
        range(0, len(paths), args.seg_batch),
        desc="segment",
        unit="batch",
    ):
        batch_paths = paths[
            start:start + args.seg_batch
        ]

        frames = []
        positions = []

        local_masks: list[
            Optional[np.ndarray]
        ] = [
            None for _ in batch_paths
        ]

        for index, path in enumerate(
            batch_paths
        ):
            frame = read_bgr(path)

            if frame is None:
                continue

            frames.append(
                fit_to_canvas(frame)
            )

            positions.append(index)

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

            results = model.predict(
                **kwargs
            )

            for result, position in zip(
                results,
                positions,
            ):
                mask = choose_center_person_mask(
                    result,
                    args.mask_threshold,
                )

                if (
                    mask is not None
                    and args.mask_erode > 0
                ):
                    kernel_size = (
                        args.mask_erode * 2 + 1
                    )

                    kernel = np.ones(
                        (
                            kernel_size,
                            kernel_size,
                        ),
                        dtype=np.uint8,
                    )

                    mask = cv2.erode(
                        mask,
                        kernel,
                        iterations=1,
                    )

                local_masks[position] = mask

        all_masks.extend(
            local_masks
        )

    return all_masks


def resolve_font(path: Optional[Path], size: int) -> ImageFont.ImageFont:
    if path is not None:
        return ImageFont.truetype(str(path), size)

    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationMono-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
    ]

    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)

    return ImageFont.load_default()


def build_text_stream(
    caption: str,
) -> str:
    result = re.sub(
        r"[^A-Za-z0-9]+",
        "",
        caption.upper(),
    )

    return (
        result
        if result
        else "PERSONSTANDING"
    )


def compute_fields(
    frame: np.ndarray,
):
    gray = cv2.cvtColor(
        frame,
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

    magnitude = cv2.magnitude(
        gx,
        gy,
    )

    angle = cv2.phase(
        gx,
        gy,
        angleInDegrees=True,
    )

    return (
        gray,
        magnitude,
        angle,
    )


def get_cell_stats(
    gray: np.ndarray,
    magnitude: np.ndarray,
    angle: np.ndarray,
    mask: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
):
    mask_roi = (
        mask[y0:y1, x0:x1] > 0
    )

    if mask_roi.size == 0:
        return 0.0, 0.0, 0.0

    ratio = float(
        np.mean(mask_roi)
    )

    if not np.any(mask_roi):
        return ratio, 0.0, 0.0

    gray_roi = (
        gray[y0:y1, x0:x1][
            mask_roi
        ]
    )

    mag_roi = (
        magnitude[y0:y1, x0:x1][
            mask_roi
        ]
    )

    angle_roi = (
        angle[y0:y1, x0:x1][
            mask_roi
        ]
    )

    luma = float(
        np.mean(gray_roi)
    )

    mean_mag = float(
        np.mean(mag_roi)
    )

    if mean_mag <= 1e-6:
        return ratio, luma, 0.0

    radians = np.deg2rad(
        angle_roi
    )

    sx = float(
        np.sum(
            np.cos(radians)
            * mag_roi
        )
    )

    sy = float(
        np.sum(
            np.sin(radians)
            * mag_roi
        )
    )

    theta = (
        math.degrees(
            math.atan2(
                sy,
                sx,
            )
        )
        if abs(sx) + abs(sy) > 1e-9
        else 0.0
    )

    return ratio, luma, theta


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


def next_token(
    stream: str,
    position: int,
    mode: str,
):
    length = {
        "char": 1,
        "pair": 2,
        "triple": 3,
    }[mode]

    token = "".join(
        stream[
            (position + offset)
            % len(stream)
        ]
        for offset in range(length)
    )

    return (
        token,
        position + length,
    )


def draw_rotated_text(
    canvas: Image.Image,
    text: str,
    font: ImageFont.ImageFont,
    x: int,
    y: int,
    angle: float,
    brightness: int,
) -> None:
    nominal = getattr(
        font,
        "size",
        10,
    )

    box_size = max(
        nominal * 10,
        64,
    )

    glyph = Image.new(
        "RGBA",
        (
            box_size,
            box_size,
        ),
        (0, 0, 0, 0),
    )

    draw = ImageDraw.Draw(
        glyph
    )

    bbox = draw.textbbox(
        (0, 0),
        text,
        font=font,
    )

    text_width = (
        bbox[2] - bbox[0]
    )

    text_height = (
        bbox[3] - bbox[1]
    )

    value = int(
        np.clip(
            brightness,
            0,
            255,
        )
    )

    draw.text(
        (
            box_size // 2 - text_width // 2 - bbox[0],
            box_size // 2 - text_height // 2 - bbox[1],
        ),
        text,
        font=font,
        fill=(value, value, value, 255),
        stroke_width=1,
        stroke_fill=(value, value, value, 255),
    )

    rotated = glyph.rotate(
        -angle,
        resample=(
            Image.Resampling.BICUBIC
        ),
        expand=True,
    )

    px = int(
        x - rotated.width / 2
    )

    py = int(
        y - rotated.height / 2
    )

    # No mask clipping here.
    canvas.paste(
        rotated,
        (px, py),
        rotated,
    )


def render_frame(
    frame: np.ndarray,
    mask: Optional[np.ndarray],
    caption: str,
    font: ImageFont.ImageFont,
    args: argparse.Namespace,
) -> np.ndarray:
    canvas = Image.new(
        "RGB",
        (WIDTH, HEIGHT),
        "black",
    )

    if mask is None:
        return cv2.cvtColor(
            np.asarray(canvas),
            cv2.COLOR_RGB2BGR,
        )

    gray, magnitude, angle = (
        compute_fields(frame)
    )

    stream = build_text_stream(
        caption
    )

    stream_position = 0

    step = args.fill_step

    for y0 in range(
        0,
        HEIGHT,
        step,
    ):
        y1 = min(
            HEIGHT,
            y0 + step,
        )

        for x0 in range(
            0,
            WIDTH,
            step,
        ):
            x1 = min(
                WIDTH,
                x0 + step,
            )

            (
                mask_ratio,
                luma,
                theta,
            ) = get_cell_stats(
                gray=gray,
                magnitude=magnitude,
                angle=angle,
                mask=mask,
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
            )

            if (
                mask_ratio
                < args.mask_ratio
            ):
                continue

            (
                token,
                stream_position,
            ) = next_token(
                stream,
                stream_position,
                args.stream_mode,
            )

            if (
                args.angle_mode
                == "gradient"
            ):
                text_angle = (
                    theta + 90.0
                ) % 180.0
            else:
                text_angle = 0.0

            text_angle = quantize_angle(
                text_angle,
                args.angle_quantize,
            )

            brightness = int(
                np.clip(
                    args.brightness
                    * (
                        1.0
                        - args.luma_modulation
                        + args.luma_modulation
                        * (
                            luma / 255.0
                        )
                    ),
                    30,
                    255,
                )
            )

            center_x = (
                x0 + x1
            ) // 2

            center_y = (
                y0 + y1
            ) // 2

            draw_rotated_text(
                canvas=canvas,
                text=token,
                font=font,
                x=center_x,
                y=center_y,
                angle=text_angle,
                brightness=brightness,
            )

    output = cv2.cvtColor(
        np.asarray(canvas),
        cv2.COLOR_RGB2BGR,
    )

    if args.outline:
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        cv2.drawContours(
            output,
            contours,
            -1,
            (255, 255, 255),
            1,
        )

    return output


def create_writer(
    path: Path,
    fps: float,
):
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
            f"cannot create output video: {path}"
        )

    return writer


def write_csv(
    path: Path,
    image_paths: list[Path],
    captions: list[str],
    masks: list[Optional[np.ndarray]],
    fps: float,
):
    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.writer(
            file
        )

        writer.writerow(
            [
                "frame",
                "time_seconds",
                "source_png",
                "caption_en",
                "person_mask_ok",
            ]
        )

        for index, (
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
                    index,
                    f"{index / fps:.6f}",
                    image_path.name,
                    caption,
                    1 if mask is not None else 0,
                ]
            )


def main() -> int:
    args = parse_args()

    input_root = (
        args.input.expanduser()
    )

    output_root = (
        args.output.expanduser()
    )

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

    print(
        f"[device] {device}"
    )

    caption_generator = (
        CaptionGenerator(
            args.caption_model,
            device,
        )
    )

    captions = generate_captions(
        paths,
        caption_generator,
        args,
    )

    del caption_generator

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"[segment] loading: "
        f"{args.seg_model}"
    )

    seg_model = YOLO(
        args.seg_model
    )

    masks = generate_masks(
        paths,
        seg_model,
        device,
        args,
    )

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

    rendered = 0

    try:
        for (
            path,
            mask,
            caption,
        ) in tqdm(
            zip(
                paths,
                masks,
                captions,
            ),
            total=len(paths),
            desc="render",
            unit="frame",
        ):
            frame = read_bgr(
                path
            )

            if frame is None:
                frame = np.zeros(
                    (
                        HEIGHT,
                        WIDTH,
                        3,
                    ),
                    dtype=np.uint8,
                )

            frame = fit_to_canvas(
                frame
            )

            output_frame = render_frame(
                frame=frame,
                mask=mask,
                caption=caption,
                font=font,
                args=args,
            )

            writer.write(
                output_frame
            )

            rendered += 1

    finally:
        writer.release()

    write_csv(
        csv_path,
        paths,
        captions,
        masks,
        args.fps,
    )

    mask_count = sum(
        mask is not None
        for mask in masks
    )

    print()
    print(
        "[done] "
        f"frames={rendered} "
        f"masks={mask_count}/{len(paths)} "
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
    raise SystemExit(
        main()
    )