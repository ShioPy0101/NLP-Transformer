#!/usr/bin/env python3
"""
semantic_pixel_field.py

WSL + Python venv 向け。
Windows/WSL上の動画を再帰探索し、

  video frames
    -> BLIP captions
    -> SentenceTransformer embeddings
    -> KMeans clustering
    -> PCA 2D semantic layout
    -> binary pixel density field
    -> FFmpeg MP4

へ変換する。

重要:
- 出力映像内にテキストは一切描画しない。
- 最終フレームは 0 / 255 の二値画素のみ。
- Matplotlib は使用しない。
- 音声は出力しない。
- 解析サンプリングFPSと出力FPSは独立。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from transformers import BlipForConditionalGeneration, BlipProcessor


VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".mkv",
    ".avi",
    ".webm",
    ".m4v",
    ".mpg",
    ".mpeg",
    ".ts",
}


@dataclass
class Sample:
    source: str
    source_index: int
    local_time: float
    global_time: float
    caption: str
    cluster: int = -1
    x: float = 0.5
    y: float = 0.5


def windows_to_wsl_path(value: str) -> Path:
    """
    C:\\Users\\name\\Videos
      -> /mnt/c/Users/name/Videos

    既に /mnt/... や通常のLinuxパスならそのまま返す。
    """
    value = value.strip()

    m = re.match(r"^([A-Za-z]):[\\/](.*)$", value)
    if not m:
        return Path(value).expanduser()

    drive = m.group(1).lower()
    rest = m.group(2).replace("\\", "/")
    return Path(f"/mnt/{drive}/{rest}")


def discover_videos(root: Path, recursive: bool) -> list[Path]:
    if root.is_file():
        if root.suffix.lower() not in VIDEO_EXTENSIONS:
            raise RuntimeError(f"unsupported video extension: {root}")
        return [root]

    if not root.exists():
        raise RuntimeError(f"input does not exist: {root}")

    iterator: Iterable[Path]
    iterator = root.rglob("*") if recursive else root.glob("*")

    videos = sorted(
        p
        for p in iterator
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )

    if not videos:
        raise RuntimeError(f"no videos found under: {root}")

    return videos


def video_metadata(path: Path) -> tuple[float, float, int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if fps <= 0 or frame_count <= 0:
        raise RuntimeError(f"invalid video metadata: {path}")

    duration = frame_count / fps
    return fps, duration, frame_count


class CaptionGenerator:
    def __init__(self, model_name: str, device: str):
        self.device = device

        print(f"[caption] loading: {model_name}")
        print(f"[caption] device : {device}")

        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(model_name)
        self.model.to(device)
        self.model.eval()

    @torch.inference_mode()
    def generate(self, frame_bgr: np.ndarray) -> str:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame_rgb)

        inputs = self.processor(
            images=image,
            return_tensors="pt",
        )
        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        generated = self.model.generate(
            **inputs,
            max_new_tokens=30,
            num_beams=3,
        )

        text = self.processor.decode(
            generated[0],
            skip_special_tokens=True,
        )
        return text.strip()


def sample_video(
    path: Path,
    source_index: int,
    global_offset: float,
    sample_fps: float,
    captioner: CaptionGenerator,
    max_seconds_per_video: float,
) -> tuple[list[Sample], float]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {path}")

    input_fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if input_fps <= 0 or frame_count <= 0:
        cap.release()
        raise RuntimeError(f"invalid video metadata: {path}")

    duration = frame_count / input_fps
    if max_seconds_per_video > 0:
        duration = min(duration, max_seconds_per_video)

    interval = 1.0 / sample_fps
    timestamp = 0.0
    result: list[Sample] = []

    print()
    print(f"[analyze] {path}")
    print(f"          input fps : {input_fps:.3f}")
    print(f"          duration  : {duration:.3f}s")
    print(f"          sample fps: {sample_fps:.3f}")

    while timestamp < duration:
        frame_index = int(round(timestamp * input_fps))
        frame_index = min(frame_index, frame_count - 1)

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if not ok:
            break

        caption = captioner.generate(frame)

        result.append(
            Sample(
                source=str(path),
                source_index=source_index,
                local_time=round(timestamp, 6),
                global_time=round(global_offset + timestamp, 6),
                caption=caption,
            )
        )

        print(
            f"\r          {timestamp:8.2f}s  "
            f"{len(result):5d} samples",
            end="",
            flush=True,
        )

        timestamp += interval

    print()
    cap.release()

    # 出力タイムラインでは動画を順番に連結して扱う。
    return result, duration


def compute_semantic_layout(
    samples: list[Sample],
    embedding_model_name: str,
    device: str,
    clusters: int,
    cluster_pull: float,
    batch_size: int,
) -> None:
    if len(samples) < 2:
        raise RuntimeError("at least two semantic samples are required")

    captions = [s.caption for s in samples]

    print()
    print(f"[embedding] loading: {embedding_model_name}")

    model = SentenceTransformer(
        embedding_model_name,
        device=device,
    )

    embeddings = model.encode(
        captions,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    n_clusters = min(max(1, clusters), len(samples))

    print(f"[cluster] KMeans: {n_clusters} clusters")

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10,
    )
    labels = kmeans.fit_predict(embeddings)

    print("[layout] PCA -> 2D")
    positions = PCA(
        n_components=2,
        random_state=42,
    ).fit_transform(embeddings).astype(np.float32)

    # クラスタリングを映像の幾何に反映する。
    # 各点をPCA空間上の所属クラスタ重心へ cluster_pull の割合だけ寄せる。
    # 色分けやラベル描画は一切しない。
    if cluster_pull > 0:
        adjusted = positions.copy()

        for cluster_id in range(n_clusters):
            mask = labels == cluster_id
            if not np.any(mask):
                continue

            centroid = positions[mask].mean(axis=0)
            adjusted[mask] = (
                centroid
                + (positions[mask] - centroid) * (1.0 - cluster_pull)
            )

        positions = adjusted

    # 外れ値で全点が中央に潰れないよう percentile で正規化。
    low = np.percentile(positions, 1.0, axis=0)
    high = np.percentile(positions, 99.0, axis=0)
    span = np.maximum(high - low, 1e-6)

    normalized = np.clip(
        (positions - low) / span,
        0.0,
        1.0,
    )

    for i, sample in enumerate(samples):
        sample.cluster = int(labels[i])
        sample.x = float(normalized[i, 0])
        sample.y = float(normalized[i, 1])

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def save_analysis(
    path: Path,
    samples: list[Sample],
    total_duration: float,
    metadata: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "version": 1,
        "total_duration": total_duration,
        "metadata": metadata,
        "samples": [asdict(s) for s in samples],
    }

    with path.open("w", encoding="utf-8") as f:
        json.dump(
            payload,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"[analysis] saved: {path}")


def load_analysis(path: Path) -> tuple[list[Sample], float, dict]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    samples = [
        Sample(**item)
        for item in payload["samples"]
    ]

    duration = float(payload["total_duration"])
    metadata = dict(payload.get("metadata", {}))

    if not samples:
        raise RuntimeError("analysis file contains no samples")

    return samples, duration, metadata


def make_disk_kernel(radius: int) -> np.ndarray:
    radius = max(0, int(radius))
    size = radius * 2 + 1

    yy, xx = np.ogrid[
        -radius : radius + 1,
        -radius : radius + 1,
    ]

    mask = (
        xx * xx + yy * yy
        <= radius * radius
    )

    kernel = np.zeros((size, size), dtype=np.float32)
    kernel[mask] = 1.0
    return kernel


def splat(
    field: np.ndarray,
    x: int,
    y: int,
    kernel: np.ndarray,
    weight: float,
) -> None:
    h, w = field.shape
    kh, kw = kernel.shape
    ry = kh // 2
    rx = kw // 2

    x0 = max(0, x - rx)
    y0 = max(0, y - ry)
    x1 = min(w, x + rx + 1)
    y1 = min(h, y + ry + 1)

    if x0 >= x1 or y0 >= y1:
        return

    kx0 = x0 - (x - rx)
    ky0 = y0 - (y - ry)
    kx1 = kx0 + (x1 - x0)
    ky1 = ky0 + (y1 - y0)

    field[y0:y1, x0:x1] += (
        kernel[ky0:ky1, kx0:kx1] * weight
    )


def prepare_pixel_positions(
    samples: list[Sample],
    width: int,
    height: int,
    margin: int,
) -> np.ndarray:
    usable_w = max(1, width - margin * 2)
    usable_h = max(1, height - margin * 2)

    result = np.zeros((len(samples), 2), dtype=np.int32)

    for i, sample in enumerate(samples):
        x = margin + int(round(sample.x * usable_w))
        y = margin + int(round(sample.y * usable_h))

        result[i, 0] = int(np.clip(x, 0, width - 1))
        result[i, 1] = int(np.clip(y, 0, height - 1))

    return result


def build_binary_frame(
    current_time: float,
    samples: list[Sample],
    pixel_positions: np.ndarray,
    width: int,
    height: int,
    kernel: np.ndarray,
    trail_seconds: float,
    decay_seconds: float,
    blur_sigma: float,
    threshold: float,
    white_background: bool,
) -> np.ndarray:
    """
    最終返却値に含まれる値は必ず 0 または 255。
    テキスト、ラベル、時刻、字幕は描画しない。
    """
    field = np.zeros(
        (height, width),
        dtype=np.float32,
    )

    for i, sample in enumerate(samples):
        age = current_time - sample.global_time

        if age < 0:
            continue

        if trail_seconds > 0 and age > trail_seconds:
            continue

        if decay_seconds > 0:
            weight = math.exp(-age / decay_seconds)
        else:
            weight = 1.0

        x = int(pixel_positions[i, 0])
        y = int(pixel_positions[i, 1])

        splat(
            field=field,
            x=x,
            y=y,
            kernel=kernel,
            weight=weight,
        )

    if blur_sigma > 0:
        # 中間的な密度場のみ連続階調。
        # この直後に必ず二値化する。
        field = cv2.GaussianBlur(
            field,
            (0, 0),
            sigmaX=blur_sigma,
            sigmaY=blur_sigma,
            borderType=cv2.BORDER_REPLICATE,
        )

    # 完全二値化。
    binary = np.where(
        field >= threshold,
        255,
        0,
    ).astype(np.uint8)

    if white_background:
        binary = 255 - binary

    return binary


def start_ffmpeg(
    output_path: Path,
    width: int,
    height: int,
    fps: float,
    crf: int,
    preset: str,
) -> subprocess.Popen:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "ffmpeg was not found in PATH. "
            "Install it in WSL: sudo apt install ffmpeg"
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    command = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-s:v",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]

    print()
    print("[ffmpeg]")
    print(" ".join(command))

    return subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
    )


def render_video(
    samples: list[Sample],
    duration: float,
    output_path: Path,
    width: int,
    height: int,
    fps: float,
    point_radius: int,
    margin: int,
    trail_seconds: float,
    decay_seconds: float,
    blur_sigma: float,
    threshold: float,
    white_background: bool,
    crf: int,
    preset: str,
    max_output_seconds: float,
) -> None:
    if max_output_seconds > 0:
        duration = min(duration, max_output_seconds)

    frame_count = int(math.ceil(duration * fps))
    if frame_count <= 0:
        raise RuntimeError("output duration is zero")

    positions = prepare_pixel_positions(
        samples=samples,
        width=width,
        height=height,
        margin=margin,
    )

    kernel = make_disk_kernel(point_radius)

    process = start_ffmpeg(
        output_path=output_path,
        width=width,
        height=height,
        fps=fps,
        crf=crf,
        preset=preset,
    )

    if process.stdin is None:
        raise RuntimeError("failed to open ffmpeg stdin")

    print()
    print("[render]")
    print(f"  resolution : {width}x{height}")
    print(f"  fps        : {fps}")
    print(f"  duration   : {duration:.3f}s")
    print(f"  frames     : {frame_count}")
    print("  pixels     : binary 0/255 only")
    print("  text       : none")
    print("  audio      : none")
    print()

    try:
        for frame_index in range(frame_count):
            current_time = frame_index / fps

            frame = build_binary_frame(
                current_time=current_time,
                samples=samples,
                pixel_positions=positions,
                width=width,
                height=height,
                kernel=kernel,
                trail_seconds=trail_seconds,
                decay_seconds=decay_seconds,
                blur_sigma=blur_sigma,
                threshold=threshold,
                white_background=white_background,
            )

            process.stdin.write(frame.tobytes())

            if (
                frame_index % max(1, int(round(fps))) == 0
                or frame_index == frame_count - 1
            ):
                print(
                    f"\r  {frame_index + 1:7d}"
                    f"/{frame_count:7d}  "
                    f"{current_time:8.2f}s",
                    end="",
                    flush=True,
                )

        print()

    except BrokenPipeError as exc:
        raise RuntimeError(
            "ffmpeg terminated while receiving raw frames"
        ) from exc

    finally:
        try:
            process.stdin.close()
        except Exception:
            pass

    return_code = process.wait()

    if return_code != 0:
        raise RuntimeError(
            f"ffmpeg failed with exit code {return_code}"
        )

    print(f"[output] saved: {output_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert recursively discovered videos into a "
            "binary black/white semantic pixel-field video. "
            "No text is rendered into the output video."
        )
    )

    parser.add_argument(
        "--input",
        help=(
            "input video or directory; "
            "Windows path such as D:\\Videos is accepted under WSL"
        ),
    )
    parser.add_argument(
        "--output",
        required=True,
        help="output MP4 path",
    )
    parser.add_argument(
        "--recursive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="search directories recursively; default: true",
    )

    parser.add_argument(
        "--analysis-json",
        default="cache/semantic_pixel_analysis.json",
        help="analysis cache JSON",
    )
    parser.add_argument(
        "--reuse-analysis",
        action="store_true",
        help="skip caption/embedding analysis and load --analysis-json",
    )

    parser.add_argument(
        "--caption-model",
        default="Salesforce/blip-image-captioning-base",
    )
    parser.add_argument(
        "--embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    parser.add_argument(
        "--sample-fps",
        type=float,
        default=0.5,
        help="semantic analysis samples per second; default: 0.5",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--clusters",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--cluster-pull",
        type=float,
        default=0.55,
        help=(
            "0..1; how strongly points are pulled toward "
            "their KMeans cluster centroid"
        ),
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=24.0,
        help="output video FPS; default: 24",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1920,
    )
    parser.add_argument(
        "--height",
        type=int,
        default=1080,
    )
    parser.add_argument(
        "--margin",
        type=int,
        default=80,
    )

    parser.add_argument(
        "--point-radius",
        type=int,
        default=2,
        help="source-point radius before density blur",
    )
    parser.add_argument(
        "--blur-sigma",
        type=float,
        default=14.0,
        help="density-field blur sigma; final image is still binary",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.025,
        help="density threshold used for final 0/255 binarization",
    )
    parser.add_argument(
        "--trail-seconds",
        type=float,
        default=12.0,
        help="how long a semantic sample remains active; 0 = forever",
    )
    parser.add_argument(
        "--decay-seconds",
        type=float,
        default=5.0,
        help="density decay time constant; 0 = no decay",
    )
    parser.add_argument(
        "--background",
        choices=["black", "white"],
        default="black",
    )

    parser.add_argument(
        "--max-seconds-per-video",
        type=float,
        default=0.0,
        help="analysis limit for each input video; 0 = full video",
    )
    parser.add_argument(
        "--max-output-seconds",
        type=float,
        default=0.0,
        help="output duration limit; 0 = full concatenated duration",
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        default=0,
        help="limit number of recursively discovered videos; 0 = unlimited",
    )

    parser.add_argument(
        "--crf",
        type=int,
        default=18,
    )
    parser.add_argument(
        "--preset",
        default="medium",
    )

    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.fps <= 0:
        raise ValueError("--fps must be > 0")

    if args.sample_fps <= 0 and not args.reuse_analysis:
        raise ValueError("--sample-fps must be > 0")

    if args.width <= 0 or args.height <= 0:
        raise ValueError("--width and --height must be > 0")

    if args.clusters <= 0:
        raise ValueError("--clusters must be > 0")

    if not 0.0 <= args.cluster_pull <= 1.0:
        raise ValueError("--cluster-pull must be between 0 and 1")

    if args.point_radius < 0:
        raise ValueError("--point-radius must be >= 0")

    if args.blur_sigma < 0:
        raise ValueError("--blur-sigma must be >= 0")

    if args.threshold < 0:
        raise ValueError("--threshold must be >= 0")

    if args.margin < 0:
        raise ValueError("--margin must be >= 0")

    if args.trail_seconds < 0:
        raise ValueError("--trail-seconds must be >= 0")

    if args.decay_seconds < 0:
        raise ValueError("--decay-seconds must be >= 0")

    if not args.reuse_analysis and not args.input:
        raise ValueError(
            "--input is required unless --reuse-analysis is used"
        )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    validate_args(args)

    output_path = windows_to_wsl_path(args.output)
    analysis_path = windows_to_wsl_path(args.analysis_json)

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print()
    print("=== semantic pixel field ===")
    print(f"device     : {device}")
    print(f"output fps : {args.fps}")
    print(f"background : {args.background}")
    print("video text : none")
    print("palette    : binary black/white")
    print()

    if args.reuse_analysis:
        print(f"[analysis] loading: {analysis_path}")
        samples, total_duration, metadata = load_analysis(
            analysis_path
        )

    else:
        input_path = windows_to_wsl_path(args.input)

        videos = discover_videos(
            input_path,
            recursive=args.recursive,
        )

        if args.max_videos > 0:
            videos = videos[: args.max_videos]

        print(f"[scan] found {len(videos)} video(s)")
        for path in videos:
            print(f"  {path}")

        captioner = CaptionGenerator(
            model_name=args.caption_model,
            device=device,
        )

        samples: list[Sample] = []
        global_offset = 0.0

        for source_index, video_path in enumerate(videos):
            video_samples, used_duration = sample_video(
                path=video_path,
                source_index=source_index,
                global_offset=global_offset,
                sample_fps=args.sample_fps,
                captioner=captioner,
                max_seconds_per_video=(
                    args.max_seconds_per_video
                ),
            )

            samples.extend(video_samples)
            global_offset += used_duration

        del captioner
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if len(samples) < 2:
            raise RuntimeError(
                "not enough semantic samples were generated"
            )

        compute_semantic_layout(
            samples=samples,
            embedding_model_name=args.embedding_model,
            device=device,
            clusters=args.clusters,
            cluster_pull=args.cluster_pull,
            batch_size=args.batch_size,
        )

        total_duration = global_offset

        metadata = {
            "input": str(input_path),
            "video_count": len(videos),
            "sample_fps": args.sample_fps,
            "caption_model": args.caption_model,
            "embedding_model": args.embedding_model,
            "clusters": args.clusters,
            "cluster_pull": args.cluster_pull,
        }

        save_analysis(
            path=analysis_path,
            samples=samples,
            total_duration=total_duration,
            metadata=metadata,
        )

    render_video(
        samples=samples,
        duration=total_duration,
        output_path=output_path,
        width=args.width,
        height=args.height,
        fps=args.fps,
        point_radius=args.point_radius,
        margin=args.margin,
        trail_seconds=args.trail_seconds,
        decay_seconds=args.decay_seconds,
        blur_sigma=args.blur_sigma,
        threshold=args.threshold,
        white_background=(
            args.background == "white"
        ),
        crf=args.crf,
        preset=args.preset,
        max_output_seconds=args.max_output_seconds,
    )


if __name__ == "__main__":
    main()