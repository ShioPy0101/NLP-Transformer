#!/usr/bin/env python3
"""
t12.py

速度最優先の「全YOLOクラス」物体抽出動画生成スクリプト。

WSL から Windows 側の動画ディレクトリを再帰走査し、
YOLO が一般物体として検出できる全クラスを対象にする。

出力仕様:
- YOLO の全クラスを対象（person 限定ではない）
- 1 object track = 1 output frame
- 同じ物体は連続フレームで何度も出力しない
- class_id + bbox の時間的連続性で軽量追跡
- 検出 bbox を元フレームから切り抜く
- 1920x1080 黒背景の中央へ配置
- 元動画ごとに .objects.mp4 を生成
- .json に label / class_id / confidence / track_id / source_frame を保存

高速化:
- stride で大幅にフレーム間引き
- VideoCapture.grab() で不要フレームの retrieve を避ける
- 低解像度 YOLO inference
- batch inference
- CUDA FP16 (--half) 対応
- TensorRT .engine 指定対応

注意:
- 「同じ物体」は ReID ではなく、同一クラス + bbox の近さで判定する。
- 長時間画面外へ消えて再登場した物体は別物として出る可能性がある。
- 動画をまたいだ重複除去はしない。
- 精度よりスループットを優先する。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from tqdm import tqdm
from ultralytics import YOLO


VIDEO_EXTENSIONS = {
    ".mp4", ".mov", ".avi", ".mkv", ".m4v",
    ".mts", ".m2ts", ".mpg", ".mpeg", ".wmv", ".webm",
}

OUTPUT_WIDTH = 1920
OUTPUT_HEIGHT = 1080


@dataclass
class Detection:
    class_id: int
    label: str
    confidence: float
    bbox: tuple[float, float, float, float]


@dataclass
class Track:
    track_id: int
    class_id: int
    label: str
    bbox: tuple[float, float, float, float]
    last_sample_index: int
    emitted: bool = False


@dataclass
class EmittedObject:
    track_id: int
    class_id: int
    label: str
    confidence: float
    source_frame: int
    sample_index: int
    bbox_xyxy: list[float]


@dataclass
class VideoStats:
    input: str
    output: str
    status: str

    source_width: int = 0
    source_height: int = 0
    source_fps: float = 0.0
    source_frames: int = 0

    sampled_frames: int = 0
    detections: int = 0
    tracks_created: int = 0
    emitted_objects: int = 0
    output_frames: int = 0
    output_fps: float = 0.0

    labels: dict[str, int] = field(default_factory=dict)
    objects: list[EmittedObject] = field(default_factory=list)

    elapsed_sec: float = 0.0
    error: Optional[str] = None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Fast recursive YOLO object extraction. "
            "Each lightweight object track is emitted only once."
        )
    )

    p.add_argument("input", type=Path)
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("t12_output"),
    )

    p.add_argument(
        "--model",
        default="yolo26n.pt",
        help="Ultralytics detection model (.pt or TensorRT .engine)",
    )
    p.add_argument(
        "--device",
        default="auto",
        help="auto / cuda:0 / cpu",
    )

    # Aggressive speed defaults.
    p.add_argument(
        "--stride",
        type=int,
        default=10,
        help="Inspect every Nth source frame (default: 10)",
    )
    p.add_argument(
        "--inference-size",
        type=int,
        default=320,
        help="YOLO inference image size (default: 320)",
    )
    p.add_argument(
        "--batch",
        type=int,
        default=32,
        help="Frames per inference batch (default: 32)",
    )
    p.add_argument(
        "--conf",
        type=float,
        default=0.18,
        help="Detection confidence threshold (default: 0.18)",
    )
    p.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="YOLO NMS IoU threshold (default: 0.45)",
    )
    p.add_argument(
        "--half",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use FP16 on CUDA when supported (default: true)",
    )

    # Optional class filtering.
    p.add_argument(
        "--classes",
        nargs="*",
        default=None,
        help=(
            "Optional class names to keep, e.g. "
            "--classes person car train. Default: all model classes"
        ),
    )

    # Ignore tiny boxes. Useful because low-conf/all-class mode can be noisy.
    p.add_argument(
        "--min-area-ratio",
        type=float,
        default=0.0005,
        help=(
            "Ignore detections smaller than this fraction of the source frame "
            "(default: 0.0005 = 0.05%%)"
        ),
    )

    # Crop/output.
    p.add_argument(
        "--padding",
        type=float,
        default=0.10,
        help="Padding around bbox as bbox-size fraction (default: 0.10)",
    )
    p.add_argument(
        "--upscale",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Upscale crop to fit 1920x1080 canvas (default: true)",
    )
    p.add_argument(
        "--output-fps",
        type=float,
        default=24.0,
        help="Output FPS (default: 24)",
    )

    # Lightweight class-aware tracking.
    p.add_argument(
        "--track-iou",
        type=float,
        default=0.20,
        help="Minimum IoU for track match (default: 0.20)",
    )
    p.add_argument(
        "--track-center-distance",
        type=float,
        default=1.2,
        help=(
            "Maximum center distance relative to previous bbox diagonal "
            "(default: 1.2)"
        ),
    )
    p.add_argument(
        "--track-max-gap",
        type=int,
        default=6,
        help=(
            "Forget a track after N sampled frames without a match "
            "(default: 6)"
        ),
    )

    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--dry-run", action="store_true")

    args = p.parse_args()

    if args.stride < 1:
        p.error("--stride must be >= 1")
    if args.batch < 1:
        p.error("--batch must be >= 1")
    if args.inference_size < 64:
        p.error("--inference-size must be >= 64")
    if not 0.0 <= args.conf <= 1.0:
        p.error("--conf must be between 0 and 1")
    if not 0.0 <= args.iou <= 1.0:
        p.error("--iou must be between 0 and 1")
    if args.output_fps <= 0:
        p.error("--output-fps must be > 0")
    if args.track_max_gap < 1:
        p.error("--track-max-gap must be >= 1")
    if args.min_area_ratio < 0:
        p.error("--min-area-ratio must be >= 0")

    return args


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def find_videos(root: Path) -> list[Path]:
    root = root.expanduser()

    if not root.exists():
        raise FileNotFoundError(f"input does not exist: {root}")

    if root.is_file():
        if root.suffix.lower() not in VIDEO_EXTENSIONS:
            raise ValueError(f"unsupported video: {root}")
        return [root]

    return sorted(
        (
            path
            for path in root.rglob("*")
            if path.is_file()
            and path.suffix.lower() in VIDEO_EXTENSIONS
        ),
        key=lambda path: str(path).lower(),
    )


def output_path_for(
    video: Path,
    input_root: Path,
    output_root: Path,
) -> Path:
    relative = (
        Path(video.name)
        if input_root.is_file()
        else video.relative_to(input_root)
    )
    return output_root / relative.with_suffix(".objects.mp4")


def json_path_for(output: Path) -> Path:
    return output.with_suffix(".json")


def model_names(model: YOLO) -> dict[int, str]:
    names = model.names
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    return {i: str(name) for i, name in enumerate(names)}


def resolve_class_ids(
    requested_names: Optional[list[str]],
    names: dict[int, str],
) -> Optional[list[int]]:
    if not requested_names:
        return None

    normalized = {
        label.lower(): class_id
        for class_id, label in names.items()
    }

    result: list[int] = []

    for requested in requested_names:
        key = requested.lower()
        if key not in normalized:
            available = ", ".join(names.values())
            raise ValueError(
                f"unknown class name: {requested}\n"
                f"available classes: {available}"
            )
        result.append(normalized[key])

    return sorted(set(result))


def bbox_iou(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)

    intersection = iw * ih

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def normalized_center_distance(
    current: tuple[float, float, float, float],
    previous: tuple[float, float, float, float],
) -> float:
    cx1 = (current[0] + current[2]) * 0.5
    cy1 = (current[1] + current[3]) * 0.5
    cx2 = (previous[0] + previous[2]) * 0.5
    cy2 = (previous[1] + previous[3]) * 0.5

    distance = math.hypot(cx1 - cx2, cy1 - cy2)

    previous_width = max(1.0, previous[2] - previous[0])
    previous_height = max(1.0, previous[3] - previous[1])
    previous_diagonal = math.hypot(
        previous_width,
        previous_height,
    )

    return distance / previous_diagonal


def match_tracks(
    detections: list[Detection],
    tracks: list[Track],
    sample_index: int,
    min_iou: float,
    max_center_distance: float,
    max_gap: int,
    next_track_id: int,
) -> tuple[
    list[tuple[Detection, Track, bool]],
    int,
]:
    """
    Greedy class-aware lightweight tracker.

    Only detections/tracks with the same class_id can match.
    """
    active = [
        track
        for track in tracks
        if sample_index - track.last_sample_index <= max_gap
    ]

    used_track_ids: set[int] = set()
    assignments: list[tuple[Detection, Track, bool]] = []

    detections = sorted(
        detections,
        key=lambda det: (
            (det.bbox[2] - det.bbox[0])
            * (det.bbox[3] - det.bbox[1])
        ),
        reverse=True,
    )

    for detection in detections:
        best_track: Optional[Track] = None
        best_score = -1e9

        for track in active:
            if track.track_id in used_track_ids:
                continue

            if track.class_id != detection.class_id:
                continue

            iou = bbox_iou(detection.bbox, track.bbox)
            center_distance = normalized_center_distance(
                detection.bbox,
                track.bbox,
            )

            if (
                iou < min_iou
                and center_distance > max_center_distance
            ):
                continue

            score = iou * 2.0 - center_distance

            if score > best_score:
                best_score = score
                best_track = track

        if best_track is None:
            best_track = Track(
                track_id=next_track_id,
                class_id=detection.class_id,
                label=detection.label,
                bbox=detection.bbox,
                last_sample_index=sample_index,
            )
            tracks.append(best_track)
            active.append(best_track)

            next_track_id += 1
            is_new = True
        else:
            best_track.bbox = detection.bbox
            best_track.last_sample_index = sample_index
            is_new = False

        used_track_ids.add(best_track.track_id)
        assignments.append(
            (detection, best_track, is_new)
        )

    tracks[:] = [
        track
        for track in tracks
        if sample_index - track.last_sample_index <= max_gap
    ]

    return assignments, next_track_id


def padded_box(
    bbox: tuple[float, float, float, float],
    frame_width: int,
    frame_height: int,
    padding: float,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox

    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)

    pad_x = width * padding
    pad_y = height * padding

    return (
        max(0, int(math.floor(x1 - pad_x))),
        max(0, int(math.floor(y1 - pad_y))),
        min(frame_width, int(math.ceil(x2 + pad_x))),
        min(frame_height, int(math.ceil(y2 + pad_y))),
    )


def compose_centered(
    crop: np.ndarray,
    upscale: bool,
) -> Optional[np.ndarray]:
    if crop is None or crop.size == 0:
        return None

    height, width = crop.shape[:2]

    if height <= 0 or width <= 0:
        return None

    scale = min(
        OUTPUT_WIDTH / width,
        OUTPUT_HEIGHT / height,
    )

    if not upscale:
        scale = min(scale, 1.0)

    target_width = max(1, int(round(width * scale)))
    target_height = max(1, int(round(height * scale)))

    interpolation = (
        cv2.INTER_LINEAR
        if scale > 1.0
        else cv2.INTER_AREA
    )

    resized = cv2.resize(
        crop,
        (target_width, target_height),
        interpolation=interpolation,
    )

    canvas = np.zeros(
        (OUTPUT_HEIGHT, OUTPUT_WIDTH, 3),
        dtype=np.uint8,
    )

    x = (OUTPUT_WIDTH - target_width) // 2
    y = (OUTPUT_HEIGHT - target_height) // 2

    canvas[
        y : y + target_height,
        x : x + target_width,
    ] = resized

    return canvas


def create_writer(
    path: Path,
    fps: float,
) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (OUTPUT_WIDTH, OUTPUT_HEIGHT),
    )

    if not writer.isOpened():
        raise RuntimeError(
            f"cannot create output video: {path}"
        )

    return writer


def write_stats(stats: VideoStats) -> None:
    path = json_path_for(Path(stats.output))
    path.parent.mkdir(parents=True, exist_ok=True)

    data = asdict(stats)

    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def infer_batch(
    model: YOLO,
    frames: list[np.ndarray],
    device: str,
    class_ids: Optional[list[int]],
    args: argparse.Namespace,
):
    if not frames:
        return []

    use_half = bool(
        args.half
        and device != "cpu"
        and not str(args.model).lower().endswith(".engine")
    )

    kwargs = dict(
        source=frames,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.inference_size,
        device=device,
        batch=len(frames),
        verbose=False,
    )

    # None means all model classes.
    if class_ids is not None:
        kwargs["classes"] = class_ids

    if use_half:
        kwargs["half"] = True

    return model.predict(**kwargs)


def process_batch(
    *,
    model: YOLO,
    batch_frames: list[np.ndarray],
    batch_sample_indices: list[int],
    batch_source_indices: list[int],
    writer: cv2.VideoWriter,
    tracks: list[Track],
    next_track_id: int,
    device: str,
    class_ids: Optional[list[int]],
    names: dict[int, str],
    args: argparse.Namespace,
    stats: VideoStats,
) -> int:
    results = infer_batch(
        model=model,
        frames=batch_frames,
        device=device,
        class_ids=class_ids,
        args=args,
    )

    label_counter = Counter(stats.labels)

    for (
        frame,
        sample_index,
        source_frame,
        result,
    ) in zip(
        batch_frames,
        batch_sample_indices,
        batch_source_indices,
        results,
    ):
        frame_height, frame_width = frame.shape[:2]
        frame_area = max(1, frame_width * frame_height)

        detections: list[Detection] = []

        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls.item())
                confidence = float(box.conf.item())

                coords = (
                    box.xyxy[0]
                    .detach()
                    .cpu()
                    .tolist()
                )

                bbox = tuple(map(float, coords))
                x1, y1, x2, y2 = bbox

                box_area = (
                    max(0.0, x2 - x1)
                    * max(0.0, y2 - y1)
                )

                if (
                    box_area / frame_area
                    < args.min_area_ratio
                ):
                    continue

                detections.append(
                    Detection(
                        class_id=class_id,
                        label=names.get(
                            class_id,
                            f"class_{class_id}",
                        ),
                        confidence=confidence,
                        bbox=bbox,
                    )
                )

        stats.detections += len(detections)

        if not detections:
            tracks[:] = [
                track
                for track in tracks
                if (
                    sample_index
                    - track.last_sample_index
                    <= args.track_max_gap
                )
            ]
            continue

        assignments, next_track_id = match_tracks(
            detections=detections,
            tracks=tracks,
            sample_index=sample_index,
            min_iou=args.track_iou,
            max_center_distance=args.track_center_distance,
            max_gap=args.track_max_gap,
            next_track_id=next_track_id,
        )

        for detection, track, is_new in assignments:
            if is_new:
                stats.tracks_created += 1

            if track.emitted:
                continue

            x1, y1, x2, y2 = padded_box(
                detection.bbox,
                frame_width,
                frame_height,
                args.padding,
            )

            if x2 <= x1 or y2 <= y1:
                continue

            crop = frame[y1:y2, x1:x2]

            composed = compose_centered(
                crop,
                args.upscale,
            )

            if composed is None:
                continue

            writer.write(composed)
            track.emitted = True

            stats.emitted_objects += 1
            stats.output_frames += 1

            label_counter[detection.label] += 1

            stats.objects.append(
                EmittedObject(
                    track_id=track.track_id,
                    class_id=detection.class_id,
                    label=detection.label,
                    confidence=round(
                        detection.confidence,
                        6,
                    ),
                    source_frame=source_frame,
                    sample_index=sample_index,
                    bbox_xyxy=[
                        round(v, 2)
                        for v in detection.bbox
                    ],
                )
            )

    stats.labels = dict(
        sorted(
            label_counter.items(),
            key=lambda item: (-item[1], item[0]),
        )
    )

    return next_track_id


def analyze_video(
    video_path: Path,
    output_path: Path,
    model: YOLO,
    device: str,
    class_ids: Optional[list[int]],
    names: dict[int, str],
    args: argparse.Namespace,
) -> VideoStats:
    started = time.perf_counter()

    stats = VideoStats(
        input=str(video_path),
        output=str(output_path),
        status="processing",
        output_fps=args.output_fps,
    )

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        stats.status = "failed"
        stats.error = "cannot open video"
        stats.elapsed_sec = time.perf_counter() - started
        write_stats(stats)
        return stats

    writer: Optional[cv2.VideoWriter] = None
    progress: Optional[tqdm] = None

    try:
        stats.source_width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )
        stats.source_height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )
        stats.source_fps = float(
            cap.get(cv2.CAP_PROP_FPS) or 0.0
        )
        stats.source_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        )

        writer = create_writer(
            output_path,
            args.output_fps,
        )

        progress = tqdm(
            total=(
                stats.source_frames
                if stats.source_frames > 0
                else None
            ),
            desc=video_path.name,
            unit="frame",
            leave=False,
        )

        tracks: list[Track] = []
        next_track_id = 1

        batch_frames: list[np.ndarray] = []
        batch_sample_indices: list[int] = []
        batch_source_indices: list[int] = []

        source_index = 0
        sample_index = 0

        while True:
            ok = cap.grab()
            if not ok:
                break

            progress.update(1)

            current_source_index = source_index
            should_sample = (
                current_source_index
                % args.stride
                == 0
            )
            source_index += 1

            if not should_sample:
                continue

            ok, frame = cap.retrieve()

            if not ok or frame is None:
                continue

            batch_frames.append(frame)
            batch_sample_indices.append(sample_index)
            batch_source_indices.append(
                current_source_index
            )

            stats.sampled_frames += 1
            sample_index += 1

            if len(batch_frames) >= args.batch:
                next_track_id = process_batch(
                    model=model,
                    batch_frames=batch_frames,
                    batch_sample_indices=(
                        batch_sample_indices
                    ),
                    batch_source_indices=(
                        batch_source_indices
                    ),
                    writer=writer,
                    tracks=tracks,
                    next_track_id=next_track_id,
                    device=device,
                    class_ids=class_ids,
                    names=names,
                    args=args,
                    stats=stats,
                )

                batch_frames.clear()
                batch_sample_indices.clear()
                batch_source_indices.clear()

        if batch_frames:
            next_track_id = process_batch(
                model=model,
                batch_frames=batch_frames,
                batch_sample_indices=(
                    batch_sample_indices
                ),
                batch_source_indices=(
                    batch_source_indices
                ),
                writer=writer,
                tracks=tracks,
                next_track_id=next_track_id,
                device=device,
                class_ids=class_ids,
                names=names,
                args=args,
                stats=stats,
            )

        stats.status = "completed"

    except KeyboardInterrupt:
        stats.status = "interrupted"
        raise

    except Exception as exc:
        stats.status = "failed"
        stats.error = (
            f"{type(exc).__name__}: {exc}"
        )

    finally:
        cap.release()

        if writer is not None:
            writer.release()

        if progress is not None:
            progress.close()

        stats.elapsed_sec = (
            time.perf_counter() - started
        )

        write_stats(stats)

    return stats


def main() -> int:
    args = parse_args()

    input_root = args.input.expanduser()
    output_root = args.output.expanduser()

    try:
        videos = find_videos(input_root)
    except Exception as exc:
        print(
            f"[error] {exc}",
            file=sys.stderr,
        )
        return 1

    if args.limit is not None:
        videos = videos[: args.limit]

    print(f"[scan] found {len(videos)} video(s)")

    if args.dry_run:
        for video in videos:
            print(video)
        return 0

    if not videos:
        return 0

    device = resolve_device(args.device)

    print(f"[model]  {args.model}")
    print(f"[device] {device}")
    print(
        "[speed] "
        f"stride={args.stride} "
        f"imgsz={args.inference_size} "
        f"batch={args.batch} "
        f"half={args.half}"
    )

    model = YOLO(args.model)
    names = model_names(model)

    try:
        class_ids = resolve_class_ids(
            args.classes,
            names,
        )
    except ValueError as exc:
        print(
            f"[error] {exc}",
            file=sys.stderr,
        )
        return 1

    if class_ids is None:
        print(
            f"[classes] all ({len(names)} classes)"
        )
    else:
        selected = [
            names[class_id]
            for class_id in class_ids
        ]
        print(
            "[classes] "
            + ", ".join(selected)
        )

    print(
        "[track] "
        f"iou={args.track_iou} "
        f"center={args.track_center_distance} "
        f"max_gap={args.track_max_gap}"
    )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    completed = 0
    skipped = 0
    failed = 0
    total_objects = 0
    global_labels: Counter[str] = Counter()

    try:
        for index, video in enumerate(
            videos,
            start=1,
        ):
            output = output_path_for(
                video,
                input_root,
                output_root,
            )

            print(
                f"\n[{index}/{len(videos)}] "
                f"{video}"
            )

            if (
                output.exists()
                and not args.overwrite
            ):
                print(f"[skip] {output}")
                skipped += 1
                continue

            stats = analyze_video(
                video_path=video,
                output_path=output,
                model=model,
                device=device,
                class_ids=class_ids,
                names=names,
                args=args,
            )

            if stats.status == "completed":
                completed += 1
                total_objects += (
                    stats.emitted_objects
                )
                global_labels.update(stats.labels)

                top_labels = ", ".join(
                    f"{label}:{count}"
                    for label, count
                    in list(stats.labels.items())[:8]
                )

                print(
                    "[done] "
                    f"sampled={stats.sampled_frames} "
                    f"detections={stats.detections} "
                    f"unique_objects={stats.emitted_objects} "
                    f"time={stats.elapsed_sec:.1f}s"
                )

                if top_labels:
                    print(
                        f"       labels={top_labels}"
                    )

            else:
                failed += 1
                print(
                    f"[failed] {stats.error}",
                    file=sys.stderr,
                )

    except KeyboardInterrupt:
        print(
            "\n[interrupt] stopped",
            file=sys.stderr,
        )
        return 130

    print()
    print(
        "[summary] "
        f"completed={completed} "
        f"skipped={skipped} "
        f"failed={failed} "
        f"emitted_objects={total_objects}"
    )

    if global_labels:
        print(
            "[labels] "
            + ", ".join(
                f"{label}:{count}"
                for label, count
                in global_labels.most_common(20)
            )
        )

    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())