#!/usr/bin/env python3
"""
t11.py

速度最優先の人物抽出動画生成スクリプト。

WSL から Windows 側の動画ディレクトリを再帰走査し、
人物検出対象フレームを大きく間引きながら高速に探索する。

出力仕様:
- 検出された人物を bbox で切り抜く
- 1920x1080 黒背景の中央へ配置
- 「同じ人物」は連続フレームで何度も出さない
- 軽量トラッカーで同一人物と推定された track につき、最初の1回だけ出力
- 1人物 = 1出力フレーム
- 人物がいないフレームは出力しない
- 元動画ごとに .people.mp4 を生成

高速化:
- stride で大幅にフレームを間引く
- VideoCapture.grab() で不要フレームの retrieve を避ける
- 低解像度で人物検出
- 複数フレームを batch 推論
- CUDA では FP16 を利用可能
- person class のみ
- TensorRT .engine 指定にも対応

重要:
- 「同じ人物」の判定は動画内の時間的連続性 + bbox の近さのみ。
- 顔認識/ReIDではない。
- 一度画面外へ消えて長時間後に再登場した場合は別人物扱いになる場合がある。
- 動画をまたいだ同一人物判定はしない。
- 精度より速度を優先。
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

PERSON_CLASS_ID = 0
OUTPUT_WIDTH = 1920
OUTPUT_HEIGHT = 1080


@dataclass
class Track:
    track_id: int
    bbox: tuple[float, float, float, float]
    last_sample_index: int
    emitted: bool = False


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
    emitted_people: int = 0
    output_frames: int = 0
    output_fps: float = 0.0
    elapsed_sec: float = 0.0
    error: Optional[str] = None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Fast recursive person extraction. "
            "Each tracked person is emitted only once."
        )
    )

    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", type=Path, default=Path("t11_output"))

    p.add_argument(
        "--model",
        default="yolo26n.pt",
        help="Ultralytics model (.pt or TensorRT .engine)",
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
        help="Detection input size (default: 320)",
    )
    p.add_argument(
        "--batch",
        type=int,
        default=32,
        help="Frames per YOLO batch (default: 32)",
    )
    p.add_argument(
        "--conf",
        type=float,
        default=0.18,
        help="Person confidence threshold (default: 0.18)",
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
        help="Use FP16 on CUDA when possible (default: true)",
    )

    # Crop/output.
    p.add_argument(
        "--padding",
        type=float,
        default=0.10,
        help="Padding around detected person bbox (default: 0.10)",
    )
    p.add_argument(
        "--upscale",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enlarge small crops on 1920x1080 canvas (default: true)",
    )
    p.add_argument(
        "--output-fps",
        type=float,
        default=24.0,
        help="Output FPS (default: 24)",
    )

    # Lightweight tracking.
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
        help=(
            "Maximum normalized center distance for track match. "
            "Relative to previous bbox diagonal (default: 1.2)"
        ),
    )
    p.add_argument(
        "--track-max-gap",
        type=int,
        default=6,
        help=(
            "Forget a track after this many sampled frames without match "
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
        p.error("--inference-size is too small")
    if not 0.0 <= args.conf <= 1.0:
        p.error("--conf must be between 0 and 1")
    if args.output_fps <= 0:
        p.error("--output-fps must be > 0")
    if args.track_max_gap < 1:
        p.error("--track-max-gap must be >= 1")

    return args


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def find_videos(root: Path) -> list[Path]:
    root = root.expanduser()

    if not root.exists():
        raise FileNotFoundError(root)

    if root.is_file():
        if root.suffix.lower() not in VIDEO_EXTENSIONS:
            raise ValueError(f"unsupported video: {root}")
        return [root]

    return sorted(
        (
            p for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
        ),
        key=lambda p: str(p).lower(),
    )


def output_path_for(video: Path, root: Path, out_root: Path) -> Path:
    rel = Path(video.name) if root.is_file() else video.relative_to(root)
    return out_root / rel.with_suffix(".people.mp4")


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

    dist = math.hypot(cx1 - cx2, cy1 - cy2)

    pw = max(1.0, previous[2] - previous[0])
    ph = max(1.0, previous[3] - previous[1])
    diag = math.hypot(pw, ph)

    return dist / diag


def match_tracks(
    detections: list[tuple[float, float, float, float]],
    tracks: list[Track],
    sample_index: int,
    min_iou: float,
    max_center_distance: float,
    max_gap: int,
    next_track_id: int,
) -> tuple[list[tuple[tuple[float, float, float, float], Track, bool]], int]:
    """
    Returns [(bbox, track, is_new_track), ...].

    Greedy lightweight matching:
    - recent tracks only
    - choose best score using IoU and center distance
    """
    active = [
        t for t in tracks
        if sample_index - t.last_sample_index <= max_gap
    ]

    used_track_ids: set[int] = set()
    assignments = []

    # Larger detections first tends to be more stable.
    detections = sorted(
        detections,
        key=lambda b: (b[2] - b[0]) * (b[3] - b[1]),
        reverse=True,
    )

    for det in detections:
        best_track: Optional[Track] = None
        best_score = -1e9

        for track in active:
            if track.track_id in used_track_ids:
                continue

            iou = bbox_iou(det, track.bbox)
            center_dist = normalized_center_distance(det, track.bbox)

            if iou < min_iou and center_dist > max_center_distance:
                continue

            # IoU is preferred, center-distance helps during larger motion.
            score = iou * 2.0 - center_dist

            if score > best_score:
                best_score = score
                best_track = track

        if best_track is None:
            best_track = Track(
                track_id=next_track_id,
                bbox=det,
                last_sample_index=sample_index,
                emitted=False,
            )
            tracks.append(best_track)
            active.append(best_track)
            next_track_id += 1
            is_new = True
        else:
            best_track.bbox = det
            best_track.last_sample_index = sample_index
            is_new = False

        used_track_ids.add(best_track.track_id)
        assignments.append((det, best_track, is_new))

    # Remove stale tracks to keep matching cheap.
    tracks[:] = [
        t for t in tracks
        if sample_index - t.last_sample_index <= max_gap
    ]

    return assignments, next_track_id


def padded_box(
    bbox: tuple[float, float, float, float],
    width: int,
    height: int,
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
        min(width, int(math.ceil(x2 + px))),
        min(height, int(math.ceil(y2 + py))),
    )


def compose_centered(crop: np.ndarray, upscale: bool) -> Optional[np.ndarray]:
    if crop is None or crop.size == 0:
        return None

    h, w = crop.shape[:2]
    if h <= 0 or w <= 0:
        return None

    scale = min(OUTPUT_WIDTH / w, OUTPUT_HEIGHT / h)
    if not upscale:
        scale = min(scale, 1.0)

    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    interpolation = cv2.INTER_LINEAR if scale > 1 else cv2.INTER_AREA
    resized = cv2.resize(crop, (new_w, new_h), interpolation=interpolation)

    canvas = np.zeros((OUTPUT_HEIGHT, OUTPUT_WIDTH, 3), dtype=np.uint8)
    x = (OUTPUT_WIDTH - new_w) // 2
    y = (OUTPUT_HEIGHT - new_h) // 2
    canvas[y:y + new_h, x:x + new_w] = resized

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

    use_half = bool(
        args.half
        and device != "cpu"
        and not str(args.model).lower().endswith(".engine")
    )

    return model.predict(
        source=frames,
        classes=[PERSON_CLASS_ID],
        conf=args.conf,
        iou=args.iou,
        imgsz=args.inference_size,
        device=device,
        half=use_half,
        batch=len(frames),
        verbose=False,
    )


def process_batch(
    *,
    model: YOLO,
    batch_frames: list[np.ndarray],
    batch_sample_indices: list[int],
    writer: cv2.VideoWriter,
    tracks: list[Track],
    next_track_id: int,
    device: str,
    args: argparse.Namespace,
    stats: VideoStats,
) -> int:
    results = infer_batch(model, batch_frames, device, args)

    for frame, sample_index, result in zip(
        batch_frames,
        batch_sample_indices,
        results,
    ):
        detections: list[tuple[float, float, float, float]] = []

        if result.boxes is not None:
            for box in result.boxes:
                if int(box.cls.item()) != PERSON_CLASS_ID:
                    continue

                coords = box.xyxy[0].detach().cpu().tolist()
                detections.append(tuple(map(float, coords)))

        stats.detections += len(detections)

        if not detections:
            # Still age tracks.
            tracks[:] = [
                t for t in tracks
                if sample_index - t.last_sample_index <= args.track_max_gap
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

        frame_h, frame_w = frame.shape[:2]

        for bbox, track, is_new in assignments:
            if is_new:
                stats.tracks_created += 1

            # Same track/person was already emitted -> do nothing.
            if track.emitted:
                continue

            x1, y1, x2, y2 = padded_box(
                bbox,
                frame_w,
                frame_h,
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

        source_index = 0
        sample_index = 0

        while True:
            # grab() advances to the next packet/frame without retrieving image data.
            ok = cap.grab()
            if not ok:
                break

            progress.update(1)

            should_sample = (source_index % args.stride == 0)
            source_index += 1

            if not should_sample:
                continue

            ok, frame = cap.retrieve()
            if not ok or frame is None:
                continue

            batch_frames.append(frame)
            batch_sample_indices.append(sample_index)

            stats.sampled_frames += 1
            sample_index += 1

            if len(batch_frames) >= args.batch:
                next_track_id = process_batch(
                    model=model,
                    batch_frames=batch_frames,
                    batch_sample_indices=batch_sample_indices,
                    writer=writer,
                    tracks=tracks,
                    next_track_id=next_track_id,
                    device=device,
                    args=args,
                    stats=stats,
                )
                batch_frames.clear()
                batch_sample_indices.clear()

        if batch_frames:
            next_track_id = process_batch(
                model=model,
                batch_frames=batch_frames,
                batch_sample_indices=batch_sample_indices,
                writer=writer,
                tracks=tracks,
                next_track_id=next_track_id,
                device=device,
                args=args,
                stats=stats,
            )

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

        stats.elapsed_sec = time.perf_counter() - started
        write_stats(stats)

    return stats


def main() -> int:
    args = parse_args()

    root = args.input.expanduser()
    out_root = args.output.expanduser()

    try:
        videos = find_videos(root)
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
        f"half={args.half}"
    )
    print(
        "[track] "
        f"iou={args.track_iou} "
        f"center={args.track_center_distance} "
        f"max_gap={args.track_max_gap}"
    )

    model = YOLO(args.model)

    out_root.mkdir(parents=True, exist_ok=True)

    completed = 0
    skipped = 0
    failed = 0
    total_people = 0

    try:
        for i, video in enumerate(videos, start=1):
            output = output_path_for(video, root, out_root)

            print(f"\n[{i}/{len(videos)}] {video}")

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
                    f"detections={stats.detections} "
                    f"unique_tracks={stats.emitted_people} "
                    f"time={stats.elapsed_sec:.1f}s"
                )
            else:
                failed += 1
                print(
                    f"[failed] {stats.error}",
                    file=sys.stderr,
                )

    except KeyboardInterrupt:
        print("\n[interrupt] stopped", file=sys.stderr)
        return 130

    print()
    print(
        "[summary] "
        f"completed={completed} "
        f"skipped={skipped} "
        f"failed={failed} "
        f"emitted_people={total_people}"
    )

    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())