#!/usr/bin/env python3
"""
t13.py

YOLO Pose を使い、「全身が見えている人物」だけを高速抽出する。

想定:
- WSL から /mnt/c, /mnt/d, /mnt/w ... の Windows 側動画を再帰走査
- 混雑した駅など、1フレームに複数人いる
- 全身が見えている人物だけ欲しい
- 1人 = 1出力フレーム
- 同じ人物は連続フレームから何度も出さない

出力:
- 元動画ごとに .fullbody.mp4
- 各人物を bbox で切り抜き
- 1920x1080 黒背景の中央へ配置
- JSON に source_frame / bbox / pose confidence / track_id を記録

全身判定:
COCO Pose 17 keypoints を使用する。

  0 nose
  1 left_eye
  2 right_eye
  3 left_ear
  4 right_ear
  5 left_shoulder
  6 right_shoulder
  7 left_elbow
  8 right_elbow
  9 left_wrist
 10 right_wrist
 11 left_hip
 12 right_hip
 13 left_knee
 14 right_knee
 15 left_ankle
 16 right_ankle

デフォルトでは以下を要求:
- 頭部 keypoint のどれか
- 左右 shoulder
- 左右 hip
- 左右 knee
- 左右 ankle
- bbox が画面端に接触していない
- bbox が小さすぎない

腕の elbow / wrist は要求しない。
腕組み・荷物・一部遮蔽で落ちすぎるのを避けるため。

速度重視:
- stride=10
- imgsz=320
- batch=32
- CUDA FP16 は quantize=16
- grab/retrieve によるフレーム間引き
- yolo26n-pose.pt をデフォルト

注意:
- 「同じ人物」は顔認識/ReIDではなく bbox の時間的連続性による軽量追跡。
- 長時間消えて再登場した人物は別人物として扱う可能性がある。
- 全身判定は pose keypoint ベースのヒューリスティック。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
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
class EmittedPerson:
    track_id: int
    source_frame: int
    sample_index: int
    box_confidence: float
    full_body_score: float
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
    person_detections: int = 0
    full_body_candidates: int = 0
    tracks_created: int = 0
    emitted_people: int = 0
    output_frames: int = 0
    output_fps: float = 0.0
    elapsed_sec: float = 0.0
    error: Optional[str] = None
    people: list[EmittedPerson] = field(default_factory=list)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Fast full-body person extraction using YOLO Pose. "
            "One unique person per output frame."
        )
    )

    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", type=Path, default=Path("t13_output"))

    p.add_argument(
        "--model",
        default="yolo26n-pose.pt",
        help="Ultralytics human pose model (default: yolo26n-pose.pt)",
    )
    p.add_argument("--device", default="auto", help="auto / cuda:0 / cpu")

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
        help="Pose inference image size (default: 320)",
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
        default=0.20,
        help="Person box confidence threshold (default: 0.20)",
    )
    p.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="NMS IoU threshold (default: 0.45)",
    )
    p.add_argument(
        "--fp16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use quantize=16 on CUDA (default: true)",
    )

    p.add_argument(
        "--kp-conf",
        type=float,
        default=0.35,
        help="Minimum keypoint confidence for full-body judgement (default: 0.35)",
    )
    p.add_argument(
        "--edge-margin",
        type=float,
        default=0.01,
        help="Reject bbox touching this fraction of image edges (default: 0.01)",
    )
    p.add_argument(
        "--min-height-ratio",
        type=float,
        default=0.08,
        help="Reject people shorter than this fraction of frame height (default: 0.08)",
    )
    p.add_argument(
        "--allow-one-leg",
        action="store_true",
        help="Allow one confidently visible knee/ankle side instead of both.",
    )
    p.add_argument(
        "--allow-one-side-torso",
        action="store_true",
        help="Allow one confidently visible shoulder/hip side instead of both.",
    )

    p.add_argument(
        "--padding",
        type=float,
        default=0.08,
        help="Padding around person bbox (default: 0.08)",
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

    p.add_argument(
        "--track-iou",
        type=float,
        default=0.20,
        help="Minimum IoU for same-person track match (default: 0.20)",
    )
    p.add_argument(
        "--track-center-distance",
        type=float,
        default=1.2,
        help="Maximum normalized center distance for track matching (default: 1.2)",
    )
    p.add_argument(
        "--track-max-gap",
        type=int,
        default=6,
        help="Forget person after N sampled frames without a match (default: 6)",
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
    if not 0.0 <= args.kp_conf <= 1.0:
        p.error("--kp-conf must be between 0 and 1")
    if not 0.0 <= args.edge_margin < 0.5:
        p.error("--edge-margin must be in [0, 0.5)")
    if not 0.0 <= args.min_height_ratio <= 1.0:
        p.error("--min-height-ratio must be between 0 and 1")
    if args.output_fps <= 0:
        p.error("--output-fps must be > 0")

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
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
        ),
        key=lambda path: str(path).lower(),
    )


def output_path_for(video: Path, input_root: Path, output_root: Path) -> Path:
    relative = (
        Path(video.name)
        if input_root.is_file()
        else video.relative_to(input_root)
    )
    return output_root / relative.with_suffix(".fullbody.mp4")


def json_path_for(output: Path) -> Path:
    return output.with_suffix(".json")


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

    pw = max(1.0, previous[2] - previous[0])
    ph = max(1.0, previous[3] - previous[1])
    diagonal = math.hypot(pw, ph)

    return distance / diagonal


def keypoint_visible(conf: np.ndarray, index: int, threshold: float) -> bool:
    return bool(index < len(conf) and conf[index] >= threshold)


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

    visible = lambda idx: keypoint_visible(keypoints_conf, idx, args.kp_conf)

    head_ok = any(visible(idx) for idx in HEAD_POINTS)
    if not head_ok:
        return False, 0.0

    left_torso = visible(LEFT_SHOULDER) and visible(LEFT_HIP)
    right_torso = visible(RIGHT_SHOULDER) and visible(RIGHT_HIP)

    torso_ok = (
        (left_torso or right_torso)
        if args.allow_one_side_torso
        else (left_torso and right_torso)
    )

    if not torso_ok:
        return False, 0.0

    left_leg = visible(LEFT_KNEE) and visible(LEFT_ANKLE)
    right_leg = visible(RIGHT_KNEE) and visible(RIGHT_ANKLE)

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
        if visible(idx)
    ]
    ankles_y = [
        float(keypoints_xy[idx][1])
        for idx in (LEFT_ANKLE, RIGHT_ANKLE)
        if visible(idx)
    ]

    if hips_y and ankles_y and np.mean(ankles_y) <= np.mean(hips_y):
        return False, 0.0

    used = [max(float(keypoints_conf[idx]) for idx in HEAD_POINTS)]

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
        if visible(idx):
            used.append(float(keypoints_conf[idx]))

    score = min(used) if used else 0.0
    return True, score


def match_tracks(
    detections: list[PersonDetection],
    tracks: list[Track],
    sample_index: int,
    args: argparse.Namespace,
    next_track_id: int,
) -> tuple[list[tuple[PersonDetection, Track, bool]], int]:
    active = [
        track
        for track in tracks
        if sample_index - track.last_sample_index <= args.track_max_gap
    ]

    used: set[int] = set()
    assignments = []

    detections = sorted(
        detections,
        key=lambda det: (
            (det.bbox[2] - det.bbox[0]) * (det.bbox[3] - det.bbox[1])
        ),
        reverse=True,
    )

    for detection in detections:
        best_track = None
        best_score = -1e9

        for track in active:
            if track.track_id in used:
                continue

            iou = bbox_iou(detection.bbox, track.bbox)
            distance = normalized_center_distance(detection.bbox, track.bbox)

            if iou < args.track_iou and distance > args.track_center_distance:
                continue

            score = iou * 2.0 - distance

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

        used.add(best_track.track_id)
        assignments.append((detection, best_track, is_new))

    tracks[:] = [
        track
        for track in tracks
        if sample_index - track.last_sample_index <= args.track_max_gap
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


def compose_centered(crop: np.ndarray, upscale: bool) -> Optional[np.ndarray]:
    if crop is None or crop.size == 0:
        return None

    height, width = crop.shape[:2]

    if height <= 0 or width <= 0:
        return None

    scale = min(OUTPUT_WIDTH / width, OUTPUT_HEIGHT / height)

    if not upscale:
        scale = min(scale, 1.0)

    target_width = max(1, int(round(width * scale)))
    target_height = max(1, int(round(height * scale)))

    interpolation = cv2.INTER_LINEAR if scale > 1.0 else cv2.INTER_AREA

    resized = cv2.resize(
        crop,
        (target_width, target_height),
        interpolation=interpolation,
    )

    canvas = np.zeros((OUTPUT_HEIGHT, OUTPUT_WIDTH, 3), dtype=np.uint8)

    x = (OUTPUT_WIDTH - target_width) // 2
    y = (OUTPUT_HEIGHT - target_height) // 2

    canvas[y:y + target_height, x:x + target_width] = resized
    return canvas


def create_writer(path: Path, fps: float) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (OUTPUT_WIDTH, OUTPUT_HEIGHT),
    )

    if not writer.isOpened():
        raise RuntimeError(f"cannot create output video: {path}")

    return writer


def write_stats(stats: VideoStats) -> None:
    path = json_path_for(Path(stats.output))
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(asdict(stats), ensure_ascii=False, indent=2),
        encoding="utf-8",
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
    writer: cv2.VideoWriter,
    tracks: list[Track],
    next_track_id: int,
    device: str,
    args: argparse.Namespace,
    stats: VideoStats,
) -> int:
    results = infer_batch(model, batch_frames, device, args)

    for frame, sample_index, source_frame, result in zip(
        batch_frames,
        batch_sample_indices,
        batch_source_indices,
        results,
    ):
        frame_height, frame_width = frame.shape[:2]
        detections: list[PersonDetection] = []

        if (
            result.boxes is None
            or result.keypoints is None
            or len(result.boxes) == 0
        ):
            tracks[:] = [
                track
                for track in tracks
                if sample_index - track.last_sample_index <= args.track_max_gap
            ]
            continue

        boxes_xyxy = result.boxes.xyxy.detach().cpu().numpy()
        boxes_conf = result.boxes.conf.detach().cpu().numpy()

        keypoints_xy = result.keypoints.xy.detach().cpu().numpy()
        keypoints_conf_tensor = result.keypoints.conf

        if keypoints_conf_tensor is None:
            continue

        keypoints_conf = keypoints_conf_tensor.detach().cpu().numpy()

        count = min(
            len(boxes_xyxy),
            len(keypoints_xy),
            len(keypoints_conf),
        )

        stats.person_detections += count

        for i in range(count):
            bbox = tuple(map(float, boxes_xyxy[i]))
            kp_xy = np.asarray(keypoints_xy[i], dtype=np.float32)
            kp_conf = np.asarray(keypoints_conf[i], dtype=np.float32)

            is_full_body, full_body_score = full_body_judgement(
                bbox=bbox,
                keypoints_xy=kp_xy,
                keypoints_conf=kp_conf,
                frame_width=frame_width,
                frame_height=frame_height,
                args=args,
            )

            detections.append(
                PersonDetection(
                    bbox=bbox,
                    box_confidence=float(boxes_conf[i]),
                    keypoints_xy=kp_xy,
                    keypoints_conf=kp_conf,
                    full_body_score=full_body_score if is_full_body else -1.0,
                )
            )

            if is_full_body:
                stats.full_body_candidates += 1

        assignments, next_track_id = match_tracks(
            detections=detections,
            tracks=tracks,
            sample_index=sample_index,
            args=args,
            next_track_id=next_track_id,
        )

        for detection, track, is_new in assignments:
            if is_new:
                stats.tracks_created += 1

            if detection.full_body_score < 0.0:
                continue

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
            composed = compose_centered(crop, args.upscale)

            if composed is None:
                continue

            writer.write(composed)
            track.emitted = True

            stats.emitted_people += 1
            stats.output_frames += 1

            stats.people.append(
                EmittedPerson(
                    track_id=track.track_id,
                    source_frame=source_frame,
                    sample_index=sample_index,
                    box_confidence=round(detection.box_confidence, 6),
                    full_body_score=round(detection.full_body_score, 6),
                    bbox_xyxy=[round(v, 2) for v in detection.bbox],
                )
            )

    return next_track_id


def analyze_video(
    video_path: Path,
    output_path: Path,
    model: YOLO,
    device: str,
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
        stats.source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        stats.source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        stats.source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        stats.source_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        writer = create_writer(output_path, args.output_fps)

        progress = tqdm(
            total=stats.source_frames if stats.source_frames > 0 else None,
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

            if current_source_index % args.stride != 0:
                continue

            ok, frame = cap.retrieve()

            if not ok or frame is None:
                continue

            batch_frames.append(frame)
            batch_sample_indices.append(sample_index)
            batch_source_indices.append(current_source_index)

            stats.sampled_frames += 1
            sample_index += 1

            if len(batch_frames) >= args.batch:
                next_track_id = process_batch(
                    model=model,
                    batch_frames=batch_frames,
                    batch_sample_indices=batch_sample_indices,
                    batch_source_indices=batch_source_indices,
                    writer=writer,
                    tracks=tracks,
                    next_track_id=next_track_id,
                    device=device,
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
                batch_sample_indices=batch_sample_indices,
                batch_source_indices=batch_source_indices,
                writer=writer,
                tracks=tracks,
                next_track_id=next_track_id,
                device=device,
                args=args,
                stats=stats,
            )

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

        if progress is not None:
            progress.close()

        stats.elapsed_sec = time.perf_counter() - started
        write_stats(stats)

    return stats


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
        videos = videos[:args.limit]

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
        f"fp16={args.fp16}"
    )
    print(
        "[fullbody] "
        f"kp_conf={args.kp_conf} "
        f"edge_margin={args.edge_margin} "
        f"min_height={args.min_height_ratio} "
        f"one_leg={args.allow_one_leg} "
        f"one_side_torso={args.allow_one_side_torso}"
    )

    model = YOLO(args.model)

    output_root.mkdir(parents=True, exist_ok=True)

    completed = 0
    skipped = 0
    failed = 0
    total_people = 0

    try:
        for index, video in enumerate(videos, start=1):
            output = output_path_for(video, input_root, output_root)

            print(f"\n[{index}/{len(videos)}] {video}")

            if output.exists() and not args.overwrite:
                print(f"[skip] {output}")
                skipped += 1
                continue

            stats = analyze_video(
                video_path=video,
                output_path=output,
                model=model,
                device=device,
                args=args,
            )

            if stats.status == "completed":
                completed += 1
                total_people += stats.emitted_people

                print(
                    "[done] "
                    f"sampled={stats.sampled_frames} "
                    f"persons={stats.person_detections} "
                    f"fullbody_hits={stats.full_body_candidates} "
                    f"unique_fullbody={stats.emitted_people} "
                    f"time={stats.elapsed_sec:.1f}s"
                )
            else:
                failed += 1
                print(f"[failed] {stats.error}", file=sys.stderr)

    except KeyboardInterrupt:
        print("\n[interrupt] stopped", file=sys.stderr)
        return 130

    print()
    print(
        "[summary] "
        f"completed={completed} "
        f"skipped={skipped} "
        f"failed={failed} "
        f"emitted_fullbody_people={total_people}"
    )

    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())