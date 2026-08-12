#!/usr/bin/env python3
"""
t10.py

WSL上からWindows側を含む動画ディレクトリを再帰走査し、
各フレームで検出された人物を「1人 = 1出力フレーム」として切り出し、
1920x1080の黒背景中央へ配置した動画を生成する。

例:
  元フレームに人物が3人いる
  -> 出力動画では、その元フレーム由来の3フレームを連続して生成
     frame A: person 1のみ中央
     frame B: person 2のみ中央
     frame C: person 3のみ中央

人物がいない元フレームは出力しない。

注意:
- これは人物bboxの矩形切り抜きです。背景除去ではありません。
- 1人のbbox内に背景が多少含まれます。
- 元動画ごとに1本の .people.mp4 を生成します。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from tqdm import tqdm
from ultralytics import YOLO


VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".m4v",
    ".mts",
    ".m2ts",
    ".mpg",
    ".mpeg",
    ".wmv",
    ".webm",
}

OUTPUT_WIDTH = 1920
OUTPUT_HEIGHT = 1080
PERSON_CLASS_ID = 0  # COCO: person


@dataclass
class VideoStats:
    input: str
    output: str
    status: str
    source_width: int = 0
    source_height: int = 0
    source_fps: float = 0.0
    source_frames: int = 0
    processed_source_frames: int = 0
    source_frames_with_person: int = 0
    detected_person_instances: int = 0
    output_frames: int = 0
    output_fps: float = 0.0
    elapsed_sec: float = 0.0
    error: Optional[str] = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Detect persons in recursively found videos and output "
            "one centered 1920x1080 frame per detected person instance."
        )
    )

    parser.add_argument(
        "input",
        type=Path,
        help=(
            'Input video or directory. '
            'Example: "/mnt/w/鉄道素材/映像素材W-HDD"'
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("t10_output"),
        help="Output root directory (default: ./t10_output)",
    )
    parser.add_argument(
        "--model",
        default="yolo26n.pt",
        help=(
            "Ultralytics detection model "
            "(default: yolo26n.pt; yolo11n.pt is also usable)"
        ),
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="auto, cuda, cuda:0, cpu, etc. (default: auto)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="YOLO inference image size (default: 640)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Person confidence threshold (default: 0.35)",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.50,
        help="YOLO NMS IoU threshold (default: 0.50)",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help=(
            "Analyze every Nth source frame. "
            "1 = all frames; 3 means every third frame."
        ),
    )
    parser.add_argument(
        "--padding",
        type=float,
        default=0.12,
        help=(
            "Padding around each person bbox as a fraction of bbox size "
            "(default: 0.12)"
        ),
    )
    parser.add_argument(
        "--upscale",
        action="store_true",
        help=(
            "Allow small person crops to be enlarged to fill the canvas. "
            "Without this flag, crops are never enlarged beyond source size."
        ),
    )
    parser.add_argument(
        "--output-fps",
        type=float,
        default=None,
        help=(
            "Force output video FPS. "
            "Default: source FPS / stride."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output videos.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only first N videos.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List target videos without inference.",
    )

    args = parser.parse_args()

    if args.stride < 1:
        parser.error("--stride must be >= 1")
    if not 0.0 <= args.conf <= 1.0:
        parser.error("--conf must be between 0 and 1")
    if not 0.0 <= args.iou <= 1.0:
        parser.error("--iou must be between 0 and 1")
    if args.padding < 0:
        parser.error("--padding must be >= 0")
    if args.output_fps is not None and args.output_fps <= 0:
        parser.error("--output-fps must be > 0")

    return args


def resolve_device(device: str) -> str:
    if device != "auto":
        return device

    if torch.cuda.is_available():
        return "cuda:0"

    return "cpu"


def find_videos(input_path: Path) -> list[Path]:
    input_path = input_path.expanduser()

    if not input_path.exists():
        raise FileNotFoundError(f"input does not exist: {input_path}")

    if input_path.is_file():
        if input_path.suffix.lower() not in VIDEO_EXTENSIONS:
            raise ValueError(f"unsupported video: {input_path}")
        return [input_path]

    videos = [
        path
        for path in input_path.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    ]

    return sorted(videos, key=lambda p: str(p).lower())


def output_path_for(
    video_path: Path,
    input_root: Path,
    output_root: Path,
) -> Path:
    if input_root.is_file():
        relative = Path(video_path.name)
    else:
        relative = video_path.relative_to(input_root)

    return output_root / relative.with_suffix(".people.mp4")


def stats_path_for(output_path: Path) -> Path:
    return output_path.with_suffix(".json")


def padded_box(
    xyxy: tuple[float, float, float, float],
    frame_width: int,
    frame_height: int,
    padding: float,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = xyxy

    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)

    pad_x = width * padding
    pad_y = height * padding

    x1 = int(max(0, np.floor(x1 - pad_x)))
    y1 = int(max(0, np.floor(y1 - pad_y)))
    x2 = int(min(frame_width, np.ceil(x2 + pad_x)))
    y2 = int(min(frame_height, np.ceil(y2 + pad_y)))

    return x1, y1, x2, y2


def centered_person_frame(
    crop: np.ndarray,
    allow_upscale: bool,
) -> Optional[np.ndarray]:
    if crop is None or crop.size == 0:
        return None

    crop_h, crop_w = crop.shape[:2]
    if crop_w <= 0 or crop_h <= 0:
        return None

    scale = min(
        OUTPUT_WIDTH / crop_w,
        OUTPUT_HEIGHT / crop_h,
    )

    if not allow_upscale:
        scale = min(1.0, scale)

    target_w = max(1, int(round(crop_w * scale)))
    target_h = max(1, int(round(crop_h * scale)))

    interpolation = (
        cv2.INTER_CUBIC
        if scale > 1.0
        else cv2.INTER_AREA
    )

    resized = cv2.resize(
        crop,
        (target_w, target_h),
        interpolation=interpolation,
    )

    canvas = np.zeros(
        (OUTPUT_HEIGHT, OUTPUT_WIDTH, 3),
        dtype=np.uint8,
    )

    x = (OUTPUT_WIDTH - target_w) // 2
    y = (OUTPUT_HEIGHT - target_h) // 2

    canvas[
        y : y + target_h,
        x : x + target_w,
    ] = resized

    return canvas


def create_writer(
    output_path: Path,
    fps: float,
) -> cv2.VideoWriter:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (OUTPUT_WIDTH, OUTPUT_HEIGHT),
    )

    if not writer.isOpened():
        raise RuntimeError(
            f"failed to open video writer: {output_path}"
        )

    return writer


def write_stats(stats: VideoStats) -> None:
    path = stats_path_for(Path(stats.output))
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(
            asdict(stats),
            f,
            ensure_ascii=False,
            indent=2,
        )


def analyze_video(
    video_path: Path,
    output_path: Path,
    model: YOLO,
    device: str,
    args: argparse.Namespace,
) -> VideoStats:
    started_at = time.perf_counter()

    stats = VideoStats(
        input=str(video_path),
        output=str(output_path),
        status="processing",
    )

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        stats.status = "failed"
        stats.error = "cannot open video"
        stats.elapsed_sec = time.perf_counter() - started_at
        write_stats(stats)
        return stats

    writer: Optional[cv2.VideoWriter] = None

    try:
        source_fps = float(cap.get(cv2.CAP_PROP_FPS))
        source_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if not np.isfinite(source_fps) or source_fps <= 0:
            source_fps = 30.0

        output_fps = (
            args.output_fps
            if args.output_fps is not None
            else source_fps / args.stride
        )

        # Excessively low FPS can cause compatibility issues.
        output_fps = max(1.0, output_fps)

        stats.source_fps = source_fps
        stats.source_frames = source_frames
        stats.source_width = source_width
        stats.source_height = source_height
        stats.output_fps = output_fps

        writer = create_writer(output_path, output_fps)

        progress = tqdm(
            total=source_frames if source_frames > 0 else None,
            desc=video_path.name,
            unit="frame",
            leave=False,
        )

        source_frame_index = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            progress.update(1)

            should_process = (
                source_frame_index % args.stride == 0
            )

            source_frame_index += 1

            if not should_process:
                continue

            stats.processed_source_frames += 1

            # classes=[0] restricts inference output to COCO person.
            results = model.predict(
                source=frame,
                classes=[PERSON_CLASS_ID],
                conf=args.conf,
                iou=args.iou,
                imgsz=args.imgsz,
                device=device,
                verbose=False,
            )

            if not results:
                continue

            result = results[0]
            boxes = result.boxes

            if boxes is None or len(boxes) == 0:
                continue

            # One source frame may generate multiple output frames.
            # Sort left-to-right for deterministic output ordering.
            persons: list[
                tuple[float, tuple[float, float, float, float]]
            ] = []

            for box in boxes:
                cls_id = int(box.cls.item())

                if cls_id != PERSON_CLASS_ID:
                    continue

                coords = box.xyxy[0].detach().cpu().tolist()
                x1, y1, x2, y2 = map(float, coords)

                center_x = (x1 + x2) / 2.0

                persons.append(
                    (
                        center_x,
                        (x1, y1, x2, y2),
                    )
                )

            if not persons:
                continue

            stats.source_frames_with_person += 1

            persons.sort(key=lambda item: item[0])

            frame_h, frame_w = frame.shape[:2]

            for _, xyxy in persons:
                x1, y1, x2, y2 = padded_box(
                    xyxy,
                    frame_width=frame_w,
                    frame_height=frame_h,
                    padding=args.padding,
                )

                if x2 <= x1 or y2 <= y1:
                    continue

                crop = frame[y1:y2, x1:x2]

                composed = centered_person_frame(
                    crop,
                    allow_upscale=args.upscale,
                )

                if composed is None:
                    continue

                writer.write(composed)

                stats.detected_person_instances += 1
                stats.output_frames += 1

        progress.close()

        stats.status = "completed"

    except KeyboardInterrupt:
        stats.status = "interrupted"
        raise

    except Exception as exc:
        stats.status = "failed"
        stats.error = f"{type(exc).__name__}: {exc}"

    finally:
        cap.release()

        if writer is not None:
            writer.release()

        stats.elapsed_sec = time.perf_counter() - started_at
        write_stats(stats)

    return stats


def print_stats(stats: VideoStats) -> None:
    if stats.status == "completed":
        print(
            f"[done] {stats.input}\n"
            f"       persons={stats.detected_person_instances} "
            f"person_frames={stats.source_frames_with_person} "
            f"output={stats.output}"
        )
    else:
        print(
            f"[{stats.status}] {stats.input}: "
            f"{stats.error or ''}",
            file=sys.stderr,
        )


def main() -> int:
    args = parse_args()

    input_root = args.input.expanduser()
    output_root = args.output.expanduser()

    try:
        videos = find_videos(input_root)
    except Exception as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    if args.limit is not None:
        videos = videos[: args.limit]

    print(f"[scan] found {len(videos)} video(s)")

    if not videos:
        return 0

    for video in videos:
        print(video)

    if args.dry_run:
        return 0

    device = resolve_device(args.device)

    print(f"[model] loading: {args.model}")
    print(f"[device] {device}")

    model = YOLO(args.model)

    output_root.mkdir(parents=True, exist_ok=True)

    total_persons = 0
    completed = 0
    skipped = 0
    failed = 0

    try:
        for index, video_path in enumerate(videos, start=1):
            output_path = output_path_for(
                video_path,
                input_root,
                output_root,
            )

            print(
                f"\n[{index}/{len(videos)}] "
                f"{video_path}"
            )

            if output_path.exists() and not args.overwrite:
                print(f"[skip] exists: {output_path}")
                skipped += 1
                continue

            stats = analyze_video(
                video_path=video_path,
                output_path=output_path,
                model=model,
                device=device,
                args=args,
            )

            print_stats(stats)

            total_persons += stats.detected_person_instances

            if stats.status == "completed":
                completed += 1
            else:
                failed += 1

    except KeyboardInterrupt:
        print("\n[interrupt] stopped by user", file=sys.stderr)
        return 130

    print()
    print(
        "[summary] "
        f"completed={completed} "
        f"skipped={skipped} "
        f"failed={failed} "
        f"person_instances={total_persons}"
    )

    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())