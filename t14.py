#!/usr/bin/env python3
"""
t14.py

YOLO Pose を使い、動画群から「全身が見えている人物」だけを高速抽出し、
1人1PNGとして1つの新規ディレクトリへ平坦保存する。

特徴:
- WSL から Windows 側動画ディレクトリを再帰走査
- YOLO Pose で全身判定
- 1人物 = 1PNG
- 同じ人物は連続フレームから何度も保存しない
- 1920x1080 黒背景の中央へ人物を配置
- 元ディレクトリ構造は維持せず、出力先へすべて平坦保存
- 同名動画衝突防止のため、元動画パスの短い hash をファイル名に付与
- index.json に出所と検出情報を記録

例:
  people_png/
    DSCN8109_a1b2c3d4_f0000120_track0001.png
    DSCN8109_a1b2c3d4_f0000120_track0002.png
    DSCN8110_90ef12ab_f0000340_track0001.png
    index.json

速度重視:
- stride=10
- imgsz=320
- batch=32
- CUDA FP16 は quantize=16
- grab/retrieve で不要フレームをなるべくデコードしない
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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
    ".mp4", ".mov", ".avi", ".mkv", ".m4v",
    ".mts", ".m2ts", ".mpg", ".mpeg", ".wmv", ".webm",
}

OUTPUT_WIDTH = 1920
OUTPUT_HEIGHT = 1080

NOSE = 0
LEFT_EYE = 1
RIGHT_EYE = 2
LEFT_EAR = 3
RIGHT_EAR = 4
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_HIP = 11
RIGHT_HIP = 12
LEFT_KNEE = 13
RIGHT_KNEE = 14
LEFT_ANKLE = 15
RIGHT_ANKLE = 16

HEAD_POINTS = [NOSE, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR]


@dataclass
class PersonDetection:
    bbox: tuple[float, float, float, float]
    box_confidence: float
    keypoints_xy: np.ndarray
    keypoints_conf: np.ndarray
    full_body_score: float


@dataclass
class Track:
    track_id: int
    bbox: tuple[float, float, float, float]
    last_sample_index: int
    emitted: bool = False


@dataclass
class OutputRecord:
    file: str
    input_video: str
    source_frame: int
    sample_index: int
    track_id: int
    box_confidence: float
    full_body_score: float
    bbox_xyxy: list[float]


@dataclass
class VideoStats:
    input: str
    status: str
    source_width: int = 0
    source_height: int = 0
    source_fps: float = 0.0
    source_frames: int = 0
    sampled_frames: int = 0
    person_detections: int = 0
    full_body_candidates: int = 0
    emitted_people: int = 0
    elapsed_sec: float = 0.0
    error: Optional[str] = None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Extract unique full-body people from videos as flat 1920x1080 PNGs."
        )
    )

    p.add_argument("input", type=Path)
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("t14_people_png"),
    )

    p.add_argument(
        "--model",
        default="yolo26n-pose.pt",
        help="Ultralytics pose model (default: yolo26n-pose.pt)",
    )
    p.add_argument("--device", default="auto")

    p.add_argument("--stride", type=int, default=10)
    p.add_argument("--inference-size", type=int, default=320)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--conf", type=float, default=0.20)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument(
        "--fp16",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    p.add_argument("--kp-conf", type=float, default=0.35)
    p.add_argument("--edge-margin", type=float, default=0.01)
    p.add_argument("--min-height-ratio", type=float, default=0.08)
    p.add_argument("--allow-one-leg", action="store_true")
    p.add_argument("--allow-one-side-torso", action="store_true")

    p.add_argument("--padding", type=float, default=0.08)
    p.add_argument(
        "--upscale",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    p.add_argument("--track-iou", type=float, default=0.20)
    p.add_argument("--track-center-distance", type=float, default=1.2)
    p.add_argument("--track-max-gap", type=int, default=6)

    p.add_argument(
        "--png-compression",
        type=int,
        default=1,
        help=(
            "OpenCV PNG compression 0-9. Lower=faster/larger. "
            "Default: 1"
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
    if not 0 <= args.png_compression <= 9:
        p.error("--png-compression must be 0..9")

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
        key=lambda p: str(p).lower(),
    )


def path_hash(path: Path) -> str:
    normalized = str(path.resolve())
    return hashlib.sha1(
        normalized.encode("utf-8", errors="surrogatepass")
    ).hexdigest()[:8]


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
    inter = iw * ih

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter

    return inter / union if union > 0 else 0.0


def normalized_center_distance(
    current: tuple[float, float, float, float],
    previous: tuple[float, float, float, float],
) -> float:
    cx1 = (current[0] + current[2]) * 0.5
    cy1 = (current[1] + current[3]) * 0.5
    cx2 = (previous[0] + previous[2]) * 0.5
    cy2 = (previous[1] + previous[3]) * 0.5

    distance = math.hypot(cx1 - cx2, cy1 - cy2)

    pw = max(1.0, previous[2] - previous[0])
    ph = max(1.0, previous[3] - previous[1])
    diag = math.hypot(pw, ph)

    return distance / diag


def visible(conf: np.ndarray, idx: int, threshold: float) -> bool:
    return bool(idx < len(conf) and conf[idx] >= threshold)


def full_body_judgement(
    bbox: tuple[float, float, float, float],
    keypoints_xy: np.ndarray,
    keypoints_conf: np.ndarray,
    frame_width: int,
    frame_height: int,
    args: argparse.Namespace,
) -> tuple[bool, float]:
    if keypoints_conf is None or len(keypoints_conf) < 17:
        return False, 0.0

    x1, y1, x2, y2 = bbox
    bh = max(0.0, y2 - y1)

    if bh / max(1, frame_height) < args.min_height_ratio:
        return False, 0.0

    margin_x = frame_width * args.edge_margin
    margin_y = frame_height * args.edge_margin

    if (
        x1 <= margin_x
        or y1 <= margin_y
        or x2 >= frame_width - margin_x
        or y2 >= frame_height - margin_y
    ):
        return False, 0.0

    is_visible = lambda idx: visible(
        keypoints_conf,
        idx,
        args.kp_conf,
    )

    if not any(is_visible(idx) for idx in HEAD_POINTS):
        return False, 0.0

    left_torso = (
        is_visible(LEFT_SHOULDER)
        and is_visible(LEFT_HIP)
    )
    right_torso = (
        is_visible(RIGHT_SHOULDER)
        and is_visible(RIGHT_HIP)
    )

    torso_ok = (
        (left_torso or right_torso)
        if args.allow_one_side_torso
        else (left_torso and right_torso)
    )

    if not torso_ok:
        return False, 0.0

    left_leg = (
        is_visible(LEFT_KNEE)
        and is_visible(LEFT_ANKLE)
    )
    right_leg = (
        is_visible(RIGHT_KNEE)
        and is_visible(RIGHT_ANKLE)
    )

    legs_ok = (
        (left_leg or right_leg)
        if args.allow_one_leg
        else (left_leg and right_leg)
    )

    if not legs_ok:
        return False, 0.0

    hips_y = [
        float(keypoints_xy[idx][1])
        for idx in (LEFT_HIP, RIGHT_HIP)
        if is_visible(idx)
    ]
    ankles_y = [
        float(keypoints_xy[idx][1])
        for idx in (LEFT_ANKLE, RIGHT_ANKLE)
        if is_visible(idx)
    ]

    if hips_y and ankles_y:
        if np.mean(ankles_y) <= np.mean(hips_y):
            return False, 0.0

    used = [
        max(
            float(keypoints_conf[idx])
            for idx in HEAD_POINTS
        )
    ]

    for idx in (
        LEFT_SHOULDER,
        RIGHT_SHOULDER,
        LEFT_HIP,
        RIGHT_HIP,
        LEFT_KNEE,
        RIGHT_KNEE,
        LEFT_ANKLE,
        RIGHT_ANKLE,
    ):
        if is_visible(idx):
            used.append(float(keypoints_conf[idx]))

    return True, min(used) if used else 0.0


def match_tracks(
    detections: list[PersonDetection],
    tracks: list[Track],
    sample_index: int,
    args: argparse.Namespace,
    next_track_id: int,
) -> tuple[list[tuple[PersonDetection, Track, bool]], int]:
    active = [
        t for t in tracks
        if sample_index - t.last_sample_index <= args.track_max_gap
    ]

    used_ids: set[int] = set()
    assignments = []

    detections = sorted(
        detections,
        key=lambda det: (
            (det.bbox[2] - det.bbox[0])
            * (det.bbox[3] - det.bbox[1])
        ),
        reverse=True,
    )

    for detection in detections:
        best_track = None
        best_score = -1e9

        for track in active:
            if track.track_id in used_ids:
                continue

            iou = bbox_iou(
                detection.bbox,
                track.bbox,
            )
            dist = normalized_center_distance(
                detection.bbox,
                track.bbox,
            )

            if (
                iou < args.track_iou
                and dist > args.track_center_distance
            ):
                continue

            score = iou * 2.0 - dist

            if score > best_score:
                best_score = score
                best_track = track

        if best_track is None:
            best_track = Track(
                track_id=next_track_id,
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

        used_ids.add(best_track.track_id)
        assignments.append(
            (detection, best_track, is_new)
        )

    tracks[:] = [
        t for t in tracks
        if sample_index - t.last_sample_index <= args.track_max_gap
    ]

    return assignments, next_track_id


def padded_box(
    bbox: tuple[float, float, float, float],
    frame_width: int,
    frame_height: int,
    padding: float,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox

    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    px = bw * padding
    py = bh * padding

    return (
        max(0, int(math.floor(x1 - px))),
        max(0, int(math.floor(y1 - py))),
        min(frame_width, int(math.ceil(x2 + px))),
        min(frame_height, int(math.ceil(y2 + py))),
    )


def compose_centered(
    crop: np.ndarray,
    upscale: bool,
) -> Optional[np.ndarray]:
    if crop is None or crop.size == 0:
        return None

    h, w = crop.shape[:2]

    if h <= 0 or w <= 0:
        return None

    scale = min(
        OUTPUT_WIDTH / w,
        OUTPUT_HEIGHT / h,
    )

    if not upscale:
        scale = min(scale, 1.0)

    target_w = max(1, int(round(w * scale)))
    target_h = max(1, int(round(h * scale)))

    interpolation = (
        cv2.INTER_LINEAR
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


def output_filename(
    video_path: Path,
    source_frame: int,
    track_id: int,
) -> str:
    stem = video_path.stem
    digest = path_hash(video_path)

    return (
        f"{stem}_{digest}"
        f"_f{source_frame:08d}"
        f"_track{track_id:05d}.png"
    )


def infer_batch(
    model: YOLO,
    frames: list[np.ndarray],
    device: str,
    args: argparse.Namespace,
):
    if not frames:
        return []

    kwargs = dict(
        source=frames,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.inference_size,
        device=device,
        batch=len(frames),
        verbose=False,
        max_det=100,
    )

    if args.fp16 and device != "cpu":
        kwargs["quantize"] = 16

    return model.predict(**kwargs)


def process_batch(
    *,
    model: YOLO,
    batch_frames: list[np.ndarray],
    batch_sample_indices: list[int],
    batch_source_indices: list[int],
    tracks: list[Track],
    next_track_id: int,
    video_path: Path,
    output_root: Path,
    device: str,
    args: argparse.Namespace,
    stats: VideoStats,
    records: list[OutputRecord],
) -> int:
    results = infer_batch(
        model,
        batch_frames,
        device,
        args,
    )

    for frame, sample_index, source_frame, result in zip(
        batch_frames,
        batch_sample_indices,
        batch_source_indices,
        results,
    ):
        frame_h, frame_w = frame.shape[:2]

        detections: list[PersonDetection] = []

        if (
            result.boxes is None
            or result.keypoints is None
            or len(result.boxes) == 0
        ):
            tracks[:] = [
                t for t in tracks
                if sample_index - t.last_sample_index
                <= args.track_max_gap
            ]
            continue

        boxes_xyxy = (
            result.boxes.xyxy
            .detach()
            .cpu()
            .numpy()
        )
        boxes_conf = (
            result.boxes.conf
            .detach()
            .cpu()
            .numpy()
        )

        keypoints_xy = (
            result.keypoints.xy
            .detach()
            .cpu()
            .numpy()
        )

        kp_conf_tensor = result.keypoints.conf

        if kp_conf_tensor is None:
            continue

        keypoints_conf = (
            kp_conf_tensor
            .detach()
            .cpu()
            .numpy()
        )

        count = min(
            len(boxes_xyxy),
            len(keypoints_xy),
            len(keypoints_conf),
        )

        stats.person_detections += count

        for i in range(count):
            bbox = tuple(map(float, boxes_xyxy[i]))
            kp_xy = np.asarray(
                keypoints_xy[i],
                dtype=np.float32,
            )
            kp_conf = np.asarray(
                keypoints_conf[i],
                dtype=np.float32,
            )

            is_full_body, score = full_body_judgement(
                bbox=bbox,
                keypoints_xy=kp_xy,
                keypoints_conf=kp_conf,
                frame_width=frame_w,
                frame_height=frame_h,
                args=args,
            )

            detections.append(
                PersonDetection(
                    bbox=bbox,
                    box_confidence=float(
                        boxes_conf[i]
                    ),
                    keypoints_xy=kp_xy,
                    keypoints_conf=kp_conf,
                    full_body_score=(
                        score
                        if is_full_body
                        else -1.0
                    ),
                )
            )

            if is_full_body:
                stats.full_body_candidates += 1

        assignments, next_track_id = match_tracks(
            detections,
            tracks,
            sample_index,
            args,
            next_track_id,
        )

        for detection, track, _ in assignments:
            if detection.full_body_score < 0.0:
                continue

            if track.emitted:
                continue

            x1, y1, x2, y2 = padded_box(
                detection.bbox,
                frame_w,
                frame_h,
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

            filename = output_filename(
                video_path,
                source_frame,
                track.track_id,
            )

            destination = output_root / filename

            if destination.exists() and not args.overwrite:
                # Existing PNG is treated as already emitted.
                track.emitted = True
                continue

            ok = cv2.imwrite(
                str(destination),
                composed,
                [
                    cv2.IMWRITE_PNG_COMPRESSION,
                    args.png_compression,
                ],
            )

            if not ok:
                raise RuntimeError(
                    f"failed to write PNG: {destination}"
                )

            track.emitted = True
            stats.emitted_people += 1

            records.append(
                OutputRecord(
                    file=filename,
                    input_video=str(video_path),
                    source_frame=source_frame,
                    sample_index=sample_index,
                    track_id=track.track_id,
                    box_confidence=round(
                        detection.box_confidence,
                        6,
                    ),
                    full_body_score=round(
                        detection.full_body_score,
                        6,
                    ),
                    bbox_xyxy=[
                        round(v, 2)
                        for v in detection.bbox
                    ],
                )
            )

    return next_track_id


def analyze_video(
    video_path: Path,
    model: YOLO,
    output_root: Path,
    device: str,
    args: argparse.Namespace,
    records: list[OutputRecord],
) -> VideoStats:
    started = time.perf_counter()

    stats = VideoStats(
        input=str(video_path),
        status="processing",
    )

    cap = cv2.VideoCapture(
        str(video_path)
    )

    if not cap.isOpened():
        stats.status = "failed"
        stats.error = "cannot open video"
        stats.elapsed_sec = (
            time.perf_counter() - started
        )
        return stats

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
            source_index += 1

            if (
                current_source_index
                % args.stride
                != 0
            ):
                continue

            ok, frame = cap.retrieve()

            if not ok or frame is None:
                continue

            batch_frames.append(frame)
            batch_sample_indices.append(
                sample_index
            )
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
                    tracks=tracks,
                    next_track_id=next_track_id,
                    video_path=video_path,
                    output_root=output_root,
                    device=device,
                    args=args,
                    stats=stats,
                    records=records,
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
                tracks=tracks,
                next_track_id=next_track_id,
                video_path=video_path,
                output_root=output_root,
                device=device,
                args=args,
                stats=stats,
                records=records,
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

        if progress is not None:
            progress.close()

        stats.elapsed_sec = (
            time.perf_counter() - started
        )

    return stats


def write_index(
    output_root: Path,
    records: list[OutputRecord],
    videos: list[VideoStats],
) -> None:
    data = {
        "output_width": OUTPUT_WIDTH,
        "output_height": OUTPUT_HEIGHT,
        "count": len(records),
        "images": [
            asdict(record)
            for record in records
        ],
        "videos": [
            asdict(video)
            for video in videos
        ],
    }

    (output_root / "index.json").write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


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

    print(
        f"[scan] found {len(videos)} video(s)"
    )

    if args.dry_run:
        for video in videos:
            print(video)
        return 0

    if not videos:
        return 0

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = resolve_device(
        args.device
    )

    print(f"[model]  {args.model}")
    print(f"[device] {device}")
    print(
        "[speed] "
        f"stride={args.stride} "
        f"imgsz={args.inference_size} "
        f"batch={args.batch} "
        f"fp16={args.fp16} "
        f"png_compression={args.png_compression}"
    )

    model = YOLO(
        args.model
    )

    records: list[OutputRecord] = []
    video_stats: list[VideoStats] = []

    completed = 0
    failed = 0
    total_people = 0

    try:
        for index, video in enumerate(
            videos,
            start=1,
        ):
            print(
                f"\n[{index}/{len(videos)}] "
                f"{video}"
            )

            stats = analyze_video(
                video_path=video,
                model=model,
                output_root=output_root,
                device=device,
                args=args,
                records=records,
            )

            video_stats.append(
                stats
            )

            if stats.status == "completed":
                completed += 1
                total_people += (
                    stats.emitted_people
                )

                print(
                    "[done] "
                    f"sampled={stats.sampled_frames} "
                    f"persons={stats.person_detections} "
                    f"fullbody_hits={stats.full_body_candidates} "
                    f"saved={stats.emitted_people} "
                    f"time={stats.elapsed_sec:.1f}s"
                )
            else:
                failed += 1
                print(
                    f"[failed] {stats.error}",
                    file=sys.stderr,
                )

            # Keep index reasonably current for very long runs.
            write_index(
                output_root,
                records,
                video_stats,
            )

    except KeyboardInterrupt:
        print(
            "\n[interrupt] stopped",
            file=sys.stderr,
        )

        write_index(
            output_root,
            records,
            video_stats,
        )

        return 130

    write_index(
        output_root,
        records,
        video_stats,
    )

    print()
    print(
        "[summary] "
        f"completed={completed} "
        f"failed={failed} "
        f"saved_people={total_people}"
    )
    print(
        f"[output] {output_root}"
    )

    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())