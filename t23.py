#!/usr/bin/env python3
"""
t23.py

YOLO Segmentationで人物マスクを取得し、
その人物領域に対して文字を配置してPNG連番を書き出す。
文字自体はマスクでクリッピングしない。

主な仕様:
- 1 input PNG = 1 output PNG
- 1920x1080
- 文字サイズは24px前提の疎めデフォルト
- Boldフォント優先
- 東京メトロ路線カラー指定対応
- CSV出力
- 動画出力は任意

例:
  # PNGだけ
  python t23.py ./people_png \
    -o ./t23_output \
    --font-size 24 \
    --fill-step 30 \
    --mask-ratio 0.68 \
    --mask-erode 2 \
    --colors ginza \
    --no-video

  # 9路線カラーをフレームごとに回す
  python t23.py ./people_png \
    -o ./t23_output \
    --colors ginza,marunouchi,hibiya,tozai,chiyoda,yurakucho,hanzomon,namboku,fukutoshin \
    --color-mode cycle \
    --no-video

出力:
  t23_output/
    frames/
      000000.png
      000001.png
      ...
    captions.csv
    person_text_fill.mp4  # --no-videoを付けなければ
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

TOKYO_METRO_COLORS = {
    "ginza": "#F39700",
    "g": "#F39700",
    "marunouchi": "#E60012",
    "m": "#E60012",
    "hibiya": "#9CAEB7",
    "h": "#9CAEB7",
    "tozai": "#00A7DB",
    "t": "#00A7DB",
    "chiyoda": "#009944",
    "c": "#009944",
    "yurakucho": "#D7C447",
    "y": "#D7C447",
    "hanzomon": "#9B7CB6",
    "z": "#9B7CB6",
    "namboku": "#00ADA9",
    "n": "#00ADA9",
    "fukutoshin": "#BB641D",
    "f": "#BB641D",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Render person-mask typography to PNG frames, optionally MP4."
    )

    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", type=Path, default=Path("t23_output"))
    p.add_argument("--fps", type=float, default=30.0)

    # segmentation
    p.add_argument("--seg-model", default="yolo26n-seg.pt")
    p.add_argument("--seg-size", type=int, default=640)
    p.add_argument("--seg-batch", type=int, default=8)
    p.add_argument("--seg-conf", type=float, default=0.15)
    p.add_argument("--mask-threshold", type=float, default=0.45)
    p.add_argument("--mask-erode", type=int, default=2)

    # typography
    p.add_argument("--font", type=Path, default=None)
    p.add_argument("--font-size", type=int, default=24)
    p.add_argument("--fill-step", type=int, default=30)
    p.add_argument("--mask-ratio", type=float, default=0.68)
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
    p.add_argument("--stroke-width", type=int, default=1)
    p.add_argument("--outline", action="store_true")

    # colors
    p.add_argument(
        "--colors",
        default="ginza",
        help="Comma-separated #RRGGBB or Tokyo Metro aliases.",
    )
    p.add_argument(
        "--color-mode",
        choices=["single", "cycle"],
        default="single",
    )

    # caption
    p.add_argument(
        "--caption-model",
        default="Salesforce/blip-image-captioning-base",
    )
    p.add_argument("--caption-batch", type=int, default=12)
    p.add_argument("--caption-max-new-tokens", type=int, default=36)
    p.add_argument("--caption-prefix", default="a person")

    # output
    p.add_argument("--frames-dir", default="frames")
    p.add_argument("--png-compression", type=int, default=1)
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--video-name", default="person_text_fill.mp4")
    p.add_argument("--csv-name", default="captions.csv")

    p.add_argument("--device", default="auto")
    p.add_argument("--limit", type=int)

    args = p.parse_args()

    if args.fps <= 0:
        p.error("--fps must be > 0")
    if args.seg_batch < 1:
        p.error("--seg-batch must be >= 1")
    if args.caption_batch < 1:
        p.error("--caption-batch must be >= 1")
    if args.font_size < 4:
        p.error("--font-size must be >= 4")
    if args.fill_step < 2:
        p.error("--fill-step must be >= 2")
    if not 0 <= args.mask_ratio <= 1:
        p.error("--mask-ratio must be 0..1")
    if not 0 <= args.mask_threshold <= 1:
        p.error("--mask-threshold must be 0..1")
    if not 0 <= args.png_compression <= 9:
        p.error("--png-compression must be 0..9")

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

        inputs = self.processor(
            images=images,
            text=[prefix for _ in images],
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

        return [normalize_caption(t) for t in decoded]


def generate_captions(
    paths: list[Path],
    generator: CaptionGenerator,
    args: argparse.Namespace,
) -> list[str]:
    result: list[str] = []

    for start in tqdm(
        range(0, len(paths), args.caption_batch),
        desc="caption",
        unit="batch",
    ):
        batch = paths[start:start + args.caption_batch]

        result.extend(
            generator.generate_batch(
                batch,
                prefix=args.caption_prefix,
                max_new_tokens=args.caption_max_new_tokens,
            )
        )

    return result


def choose_center_person_mask(
    result,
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
    confidences = result.boxes.conf.detach().cpu().numpy()
    masks = result.masks.data.detach().cpu().numpy()

    frame_cx = WIDTH / 2
    frame_cy = HEIGHT / 2
    frame_diag = math.hypot(WIDTH, HEIGHT)

    best_index = None
    best_score = -1e9

    for i, cls_id in enumerate(classes):
        if cls_id != PERSON_CLASS_ID:
            continue

        x1, y1, x2, y2 = map(float, boxes[i])

        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        box_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_ratio = box_area / (WIDTH * HEIGHT)

        center_distance = math.hypot(
            cx - frame_cx,
            cy - frame_cy,
        ) / frame_diag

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

    return (mask >= threshold).astype(np.uint8) * 255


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
        batch_paths = paths[start:start + args.seg_batch]

        frames = []
        positions = []
        local_masks: list[Optional[np.ndarray]] = [None] * len(batch_paths)

        for i, path in enumerate(batch_paths):
            frame = read_bgr(path)

            if frame is None:
                continue

            frames.append(fit_to_canvas(frame))
            positions.append(i)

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

            for result, position in zip(results, positions):
                mask = choose_center_person_mask(
                    result,
                    args.mask_threshold,
                )

                if mask is not None and args.mask_erode > 0:
                    size = args.mask_erode * 2 + 1
                    kernel = np.ones((size, size), dtype=np.uint8)
                    mask = cv2.erode(mask, kernel, iterations=1)

                local_masks[position] = mask

        all_masks.extend(local_masks)

    return all_masks


def resolve_font(
    path: Optional[Path],
    size: int,
) -> ImageFont.ImageFont:
    if path is not None:
        return ImageFont.truetype(str(path), size)

    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationMono-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]

    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)

    return ImageFont.load_default()


def build_text_stream(caption: str) -> str:
    text = re.sub(r"[^A-Za-z0-9]+", "", caption.upper())
    return text if text else "PERSONSTANDING"


def compute_fields(frame: np.ndarray):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    magnitude = cv2.magnitude(gx, gy)
    angle = cv2.phase(gx, gy, angleInDegrees=True)

    return gray, magnitude, angle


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
    mask_roi = mask[y0:y1, x0:x1] > 0

    if mask_roi.size == 0:
        return 0.0, 0.0, 0.0

    ratio = float(np.mean(mask_roi))

    if not np.any(mask_roi):
        return ratio, 0.0, 0.0

    gray_roi = gray[y0:y1, x0:x1][mask_roi]
    mag_roi = magnitude[y0:y1, x0:x1][mask_roi]
    angle_roi = angle[y0:y1, x0:x1][mask_roi]

    luma = float(np.mean(gray_roi))
    mean_mag = float(np.mean(mag_roi))

    if mean_mag <= 1e-6:
        return ratio, luma, 0.0

    radians = np.deg2rad(angle_roi)

    sx = float(np.sum(np.cos(radians) * mag_roi))
    sy = float(np.sum(np.sin(radians) * mag_roi))

    theta = (
        math.degrees(math.atan2(sy, sx))
        if abs(sx) + abs(sy) > 1e-9
        else 0.0
    )

    return ratio, luma, theta


def quantize_angle(angle: float, step: float) -> float:
    if step <= 0:
        return angle
    return round(angle / step) * step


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
        stream[(position + i) % len(stream)]
        for i in range(length)
    )

    return token, position + length


def parse_single_color(
    token: str,
) -> tuple[str, tuple[int, int, int], str]:
    raw = token.strip()
    key = raw.lower()

    if key in TOKYO_METRO_COLORS:
        hex_str = TOKYO_METRO_COLORS[key]
        label = key
    else:
        if not re.fullmatch(r"#?[0-9a-fA-F]{6}", raw):
            raise ValueError(f"invalid color: {token}")

        hex_str = raw if raw.startswith("#") else f"#{raw}"
        label = hex_str

    body = hex_str.lstrip("#")

    rgb = tuple(
        int(body[i:i + 2], 16)
        for i in (0, 2, 4)
    )

    return label, rgb, f"#{body.upper()}"


def parse_color_list(spec: str):
    items = [
        item.strip()
        for item in spec.split(",")
        if item.strip()
    ]

    if not items:
        items = ["ginza"]

    return [
        parse_single_color(item)
        for item in items
    ]


def choose_frame_color(
    colors,
    frame_index: int,
    color_mode: str,
):
    if color_mode == "cycle":
        return colors[
            frame_index % len(colors)
        ]

    return colors[0]


def draw_rotated_text(
    canvas: Image.Image,
    text: str,
    font: ImageFont.ImageFont,
    x: int,
    y: int,
    angle: float,
    brightness: int,
    base_rgb: tuple[int, int, int],
    stroke_width: int,
) -> None:
    nominal = getattr(font, "size", 10)
    box_size = max(nominal * 10, 64)

    glyph = Image.new(
        "RGBA",
        (box_size, box_size),
        (0, 0, 0, 0),
    )

    draw = ImageDraw.Draw(glyph)

    bbox = draw.textbbox(
        (0, 0),
        text,
        font=font,
        stroke_width=stroke_width,
    )

    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]

    scale = max(
        0.0,
        min(1.0, brightness / 255.0),
    )

    rgb = tuple(
        int(channel * scale)
        for channel in base_rgb
    )

    draw.text(
        (
            box_size // 2 - tw // 2 - bbox[0],
            box_size // 2 - th // 2 - bbox[1],
        ),
        text,
        font=font,
        fill=(*rgb, 255),
        stroke_width=stroke_width,
        stroke_fill=(*rgb, 255),
    )

    rotated = glyph.rotate(
        -angle,
        resample=Image.Resampling.BICUBIC,
        expand=True,
    )

    px = int(x - rotated.width / 2)
    py = int(y - rotated.height / 2)

    # NOT clipping:
    # the person mask decides placement only.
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
    base_rgb: tuple[int, int, int],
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

    gray, magnitude, angle = compute_fields(frame)

    stream = build_text_stream(caption)
    position = 0
    step = args.fill_step

    for y0 in range(0, HEIGHT, step):
        y1 = min(HEIGHT, y0 + step)

        for x0 in range(0, WIDTH, step):
            x1 = min(WIDTH, x0 + step)

            mask_ratio, luma, theta = get_cell_stats(
                gray,
                magnitude,
                angle,
                mask,
                x0,
                y0,
                x1,
                y1,
            )

            if mask_ratio < args.mask_ratio:
                continue

            token, position = next_token(
                stream,
                position,
                args.stream_mode,
            )

            if args.angle_mode == "gradient":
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
                        * (luma / 255.0)
                    ),
                    30,
                    255,
                )
            )

            cx = (x0 + x1) // 2
            cy = (y0 + y1) // 2

            draw_rotated_text(
                canvas,
                token,
                font,
                cx,
                cy,
                text_angle,
                brightness,
                base_rgb,
                args.stroke_width,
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

        color_bgr = (
            base_rgb[2],
            base_rgb[1],
            base_rgb[0],
        )

        cv2.drawContours(
            output,
            contours,
            -1,
            color_bgr,
            1,
        )

    return output


def save_png(
    path: Path,
    image: np.ndarray,
    compression: int,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    ok, buffer = cv2.imencode(
        ".png",
        image,
        [cv2.IMWRITE_PNG_COMPRESSION, compression],
    )

    if not ok:
        raise RuntimeError(
            f"failed to encode png: {path}"
        )

    buffer.tofile(str(path))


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
    masks: list[Optional[np.ndarray]],
    colors,
    fps: float,
):
    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        writer = csv.writer(f)

        writer.writerow([
            "frame",
            "time_seconds",
            "source_png",
            "output_png",
            "caption_en",
            "person_mask_ok",
            "color_name",
            "color_hex",
        ])

        for frame_index, (
            image_path,
            caption,
            mask,
            color_info,
        ) in enumerate(
            zip(
                image_paths,
                captions,
                masks,
                colors,
            )
        ):
            color_name, _, color_hex = color_info

            writer.writerow([
                frame_index,
                f"{frame_index / fps:.6f}",
                image_path.name,
                f"{frame_index:06d}.png",
                caption,
                1 if mask is not None else 0,
                color_name,
                color_hex,
            ])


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

    frames_dir = (
        output_root
        / args.frames_dir
    )

    frames_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = resolve_device(
        args.device
    )

    print(
        f"[device] {device}"
    )

    parsed_colors = parse_color_list(
        args.colors
    )

    print(
        "[colors] "
        + ", ".join(
            f"{name}:{hex_str}"
            for name, _, hex_str
            in parsed_colors
        )
    )

    caption_generator = CaptionGenerator(
        args.caption_model,
        device,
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

    frame_colors = [
        choose_frame_color(
            parsed_colors,
            frame_index,
            args.color_mode,
        )
        for frame_index
        in range(len(paths))
    ]

    video_path = (
        output_root
        / args.video_name
    )

    csv_path = (
        output_root
        / args.csv_name
    )

    writer = None

    if not args.no_video:
        writer = create_writer(
            video_path,
            args.fps,
        )

    rendered = 0

    try:
        for frame_index, (
            path,
            mask,
            caption,
            color_info,
        ) in enumerate(
            tqdm(
                zip(
                    paths,
                    masks,
                    captions,
                    frame_colors,
                ),
                total=len(paths),
                desc="render",
                unit="frame",
            )
        ):
            _, base_rgb, _ = color_info

            frame = read_bgr(path)

            if frame is None:
                frame = np.zeros(
                    (HEIGHT, WIDTH, 3),
                    dtype=np.uint8,
                )

            frame = fit_to_canvas(frame)

            output_frame = render_frame(
                frame,
                mask,
                caption,
                font,
                args,
                base_rgb,
            )

            png_path = (
                frames_dir
                / f"{frame_index:06d}.png"
            )

            save_png(
                png_path,
                output_frame,
                args.png_compression,
            )

            if writer is not None:
                writer.write(
                    output_frame
                )

            rendered += 1

    finally:
        if writer is not None:
            writer.release()

    write_csv(
        csv_path,
        paths,
        captions,
        masks,
        frame_colors,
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
        f"[frames] {frames_dir}"
    )

    if writer is not None:
        print(
            f"[video]  {video_path}"
        )

    print(
        f"[csv]    {csv_path}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())