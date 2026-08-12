#!/usr/bin/env python3

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import BlipForConditionalGeneration, BlipProcessor


# ============================================================
# Text rendering
# ============================================================

def draw_rotated_char(
    canvas,
    char,
    font,
    x,
    y,
    angle,
):
    size = max(font.size * 4, 32)

    glyph = Image.new(
        "RGBA",
        (size, size),
        (0, 0, 0, 0),
    )

    draw = ImageDraw.Draw(glyph)

    bbox = draw.textbbox(
        (0, 0),
        char,
        font=font,
    )

    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]

    draw.text(
        (
            size // 2 - w // 2,
            size // 2 - h // 2,
        ),
        char,
        font=font,
        fill=(255, 255, 255, 255),
    )

    rotated = glyph.rotate(
        -angle,
        resample=Image.Resampling.BICUBIC,
        expand=True,
    )

    px = int(x - rotated.width // 2)
    py = int(y - rotated.height // 2)

    canvas.paste(
        rotated,
        (px, py),
        rotated,
    )


# ============================================================
# BLIP caption generation
# ============================================================

class CaptionGenerator:
    def __init__(
        self,
        model_name,
        device,
    ):
        print(f"loading caption model: {model_name}")
        print(f"device: {device}")

        self.device = device

        self.processor = BlipProcessor.from_pretrained(
            model_name,
        )

        self.model = BlipForConditionalGeneration.from_pretrained(
            model_name,
        )

        self.model.to(device)
        self.model.eval()

    @torch.inference_mode()
    def generate(
        self,
        frame_bgr,
    ):
        frame_rgb = cv2.cvtColor(
            frame_bgr,
            cv2.COLOR_BGR2RGB,
        )

        image = Image.fromarray(
            frame_rgb,
        )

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

        caption = self.processor.decode(
            generated[0],
            skip_special_tokens=True,
        )

        return caption.strip()


# ============================================================
# Pass 1:
# Video -> semantic captions
# ============================================================

def extract_captions(
    input_path,
    caption_interval,
    caption_generator,
    max_seconds=0,
):
    cap = cv2.VideoCapture(
        input_path,
    )

    if not cap.isOpened():
        raise RuntimeError(
            f"cannot open video: {input_path}"
        )

    fps = cap.get(
        cv2.CAP_PROP_FPS,
    )

    if fps <= 0:
        raise RuntimeError(
            "invalid input FPS"
        )

    frame_count = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT,
        )
    )

    duration = frame_count / fps

    if max_seconds > 0:
        duration = min(
            duration,
            max_seconds,
        )

    captions = []

    timestamp = 0.0

    print()
    print("=== caption extraction ===")
    print(f"input fps: {fps:.3f}")
    print(f"duration: {duration:.3f}s")
    print(
        f"caption interval: "
        f"{caption_interval:.3f}s"
    )
    print()

    while timestamp < duration:
        frame_number = int(
            round(
                timestamp * fps
            )
        )

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_number,
        )

        ok, frame = cap.read()

        if not ok:
            break

        caption = caption_generator.generate(
            frame,
        )

        item = {
            "time": round(
                timestamp,
                3,
            ),
            "frame": frame_number,
            "caption": caption,
        }

        captions.append(
            item,
        )

        print(
            f"[{timestamp:7.2f}s] "
            f"{caption}"
        )

        timestamp += caption_interval

    cap.release()

    return captions


# ============================================================
# Caption lookup
# ============================================================

def get_caption_at_time(
    captions,
    current_time,
):
    if not captions:
        return "unknown"

    result = captions[0]["caption"]

    for item in captions:
        if item["time"] <= current_time:
            result = item["caption"]
        else:
            break

    return result


# ============================================================
# Frame processing
# ============================================================

def render_frame(
    frame,
    font,
    caption,
    threshold,
    spacing,
    min_contour_length,
    blur,
):
    height, width = frame.shape[:2]

    # --------------------------------------------------------
    # Grayscale
    # --------------------------------------------------------

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY,
    )

    # --------------------------------------------------------
    # Blur
    # --------------------------------------------------------

    if blur > 1:
        blur_size = blur

        if blur_size % 2 == 0:
            blur_size += 1

        gray = cv2.GaussianBlur(
            gray,
            (
                blur_size,
                blur_size,
            ),
            0,
        )

    # --------------------------------------------------------
    # Threshold
    # --------------------------------------------------------

    _, binary = cv2.threshold(
        gray,
        threshold,
        255,
        cv2.THRESH_BINARY,
    )

    # --------------------------------------------------------
    # Contour extraction
    # --------------------------------------------------------

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_NONE,
    )

    contours = sorted(
        contours,
        key=lambda c: cv2.arcLength(
            c,
            True,
        ),
        reverse=True,
    )

    # --------------------------------------------------------
    # Output canvas
    # --------------------------------------------------------

    canvas = Image.new(
        "RGB",
        (
            width,
            height,
        ),
        "black",
    )

    # --------------------------------------------------------
    # Caption -> typography stream
    #
    # Example:
    #
    #   a person walking down a street
    #
    # becomes:
    #
    #   a · person · walking · down · a · street ·
    #
    # --------------------------------------------------------

    text_stream = (
        caption.replace(
            " ",
            " · ",
        )
        + " · "
    )

    if not text_stream.strip():
        text_stream = "unknown · "

    char_index = 0

    # --------------------------------------------------------
    # Draw characters along contours
    # --------------------------------------------------------

    for contour in contours:
        contour_length = cv2.arcLength(
            contour,
            True,
        )

        if (
            contour_length
            < min_contour_length
        ):
            continue

        points = contour[
            :,
            0,
            :,
        ]

        accumulated = 0.0

        for i in range(
            1,
            len(points),
        ):
            x1, y1 = points[
                i - 1
            ]

            x2, y2 = points[
                i
            ]

            dx = float(
                x2 - x1
            )

            dy = float(
                y2 - y1
            )

            segment_length = math.hypot(
                dx,
                dy,
            )

            accumulated += segment_length

            if accumulated < spacing:
                continue

            accumulated = 0.0

            angle = math.degrees(
                math.atan2(
                    dy,
                    dx,
                )
            )

            char = text_stream[
                char_index
                % len(text_stream)
            ]

            char_index += 1

            draw_rotated_char(
                canvas=canvas,
                char=char,
                font=font,
                x=int(x2),
                y=int(y2),
                angle=angle,
            )

    return cv2.cvtColor(
        np.array(canvas),
        cv2.COLOR_RGB2BGR,
    )


# ============================================================
# Pass 2:
# Render output video at independent FPS
# ============================================================

def render_video(
    input_path,
    output_path,
    captions,
    font,
    threshold,
    spacing,
    min_contour_length,
    blur,
    output_fps,
    max_frames,
    max_seconds,
):
    cap = cv2.VideoCapture(
        input_path,
    )

    if not cap.isOpened():
        raise RuntimeError(
            f"cannot open: {input_path}"
        )

    # --------------------------------------------------------
    # Input metadata
    # --------------------------------------------------------

    input_fps = cap.get(
        cv2.CAP_PROP_FPS,
    )

    if input_fps <= 0:
        raise RuntimeError(
            "invalid input FPS"
        )

    width = int(
        cap.get(
            cv2.CAP_PROP_FRAME_WIDTH,
        )
    )

    height = int(
        cap.get(
            cv2.CAP_PROP_FRAME_HEIGHT,
        )
    )

    total_input_frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT,
        )
    )

    duration = (
        total_input_frames
        / input_fps
    )

    if max_seconds > 0:
        duration = min(
            duration,
            max_seconds,
        )

    expected_output_frames = int(
        math.ceil(
            duration * output_fps
        )
    )

    if max_frames > 0:
        expected_output_frames = min(
            expected_output_frames,
            max_frames,
        )

    # --------------------------------------------------------
    # Video writer
    #
    # OpenCV writer creates video only.
    # Audio is intentionally not copied.
    # --------------------------------------------------------

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(
            *"mp4v"
        ),
        output_fps,
        (
            width,
            height,
        ),
    )

    if not writer.isOpened():
        raise RuntimeError(
            f"cannot create output: "
            f"{output_path}"
        )

    print()
    print("=== rendering ===")
    print(
        f"input fps : "
        f"{input_fps:.3f}"
    )
    print(
        f"output fps: "
        f"{output_fps:.3f}"
    )
    print(
        f"duration  : "
        f"{duration:.3f}s"
    )
    print(
        f"output frames: "
        f"{expected_output_frames}"
    )
    print()

    output_frame_index = 0

    while True:
        # ----------------------------------------------------
        # Output timeline determines time.
        #
        # For example at 24fps:
        #
        # frame 0  -> 0.000 sec
        # frame 1  -> 0.041666 sec
        # frame 24 -> 1.000 sec
        #
        # ----------------------------------------------------

        current_time = (
            output_frame_index
            / output_fps
        )

        if current_time >= duration:
            break

        if (
            max_frames > 0
            and output_frame_index
            >= max_frames
        ):
            break

        # ----------------------------------------------------
        # Select corresponding source frame.
        #
        # This preserves video duration when converting
        # e.g. 30fps -> 24fps or 60fps -> 24fps.
        # ----------------------------------------------------

        input_frame_index = int(
            round(
                current_time
                * input_fps
            )
        )

        # Prevent indexing beyond last frame.
        input_frame_index = min(
            input_frame_index,
            total_input_frames - 1,
        )

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            input_frame_index,
        )

        ok, frame = cap.read()

        if not ok:
            print()
            print(
                "warning: failed to read "
                f"frame {input_frame_index}"
            )
            break

        # ----------------------------------------------------
        # Select semantic caption corresponding to this time
        # ----------------------------------------------------

        caption = get_caption_at_time(
            captions,
            current_time,
        )

        # ----------------------------------------------------
        # Render typography
        # ----------------------------------------------------

        rendered = render_frame(
            frame=frame,
            font=font,
            caption=caption,
            threshold=threshold,
            spacing=spacing,
            min_contour_length=min_contour_length,
            blur=blur,
        )

        # ----------------------------------------------------
        # Write one output frame
        # ----------------------------------------------------

        writer.write(
            rendered,
        )

        output_frame_index += 1

        # Console progress roughly once per second.
        if (
            output_frame_index
            % max(
                1,
                int(output_fps),
            )
            == 0
        ):
            progress_time = (
                output_frame_index
                / output_fps
            )

            print(
                "\r"
                f"{output_frame_index}"
                f"/{expected_output_frames} "
                f"{progress_time:.2f}"
                f"/{duration:.2f}s "
                f"{caption[:50]}",
                end="",
                flush=True,
            )

    print()

    cap.release()
    writer.release()

    print(
        f"rendered frames: "
        f"{output_frame_index}"
    )


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate semantic kinetic typography "
            "from video frames using BLIP captions "
            "and contour-based text rendering."
        )
    )

    # --------------------------------------------------------
    # File options
    # --------------------------------------------------------

    parser.add_argument(
        "--input",
        required=True,
        help="input video",
    )

    parser.add_argument(
        "--output",
        required=True,
        help="output MP4",
    )

    parser.add_argument(
        "--font",
        required=True,
        help="TTF font path",
    )

    # --------------------------------------------------------
    # Typography
    # --------------------------------------------------------

    parser.add_argument(
        "--font-size",
        type=int,
        default=14,
    )

    parser.add_argument(
        "--spacing",
        type=float,
        default=11.0,
        help=(
            "distance in pixels between "
            "characters along contours"
        ),
    )

    # --------------------------------------------------------
    # Image processing
    # --------------------------------------------------------

    parser.add_argument(
        "--threshold",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--min-contour-length",
        type=float,
        default=80.0,
    )

    parser.add_argument(
        "--blur",
        type=int,
        default=5,
    )

    # --------------------------------------------------------
    # NLP / VLM
    # --------------------------------------------------------

    parser.add_argument(
        "--caption-interval",
        type=float,
        default=2.0,
        help=(
            "seconds between "
            "image-captioning samples"
        ),
    )

    parser.add_argument(
        "--model",
        default=(
            "Salesforce/"
            "blip-image-captioning-base"
        ),
    )

    parser.add_argument(
        "--captions",
        default="captions.json",
    )

    parser.add_argument(
        "--reuse-captions",
        action="store_true",
        help=(
            "reuse existing captions JSON "
            "instead of running BLIP"
        ),
    )

    # --------------------------------------------------------
    # Video
    # --------------------------------------------------------

    parser.add_argument(
        "--fps",
        type=float,
        default=24.0,
        help=(
            "output FPS; "
            "default: 24"
        ),
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help=(
            "limit output frames; "
            "0 = unlimited"
        ),
    )

    parser.add_argument(
        "--max-seconds",
        type=float,
        default=0.0,
        help=(
            "limit both caption analysis "
            "and rendering duration; "
            "0 = entire video"
        ),
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    if not (
        0 <= args.threshold <= 255
    ):
        raise ValueError(
            "--threshold must be "
            "between 0 and 255"
        )

    if args.fps <= 0:
        raise ValueError(
            "--fps must be > 0"
        )

    if args.caption_interval <= 0:
        raise ValueError(
            "--caption-interval must be > 0"
        )

    if args.spacing <= 0:
        raise ValueError(
            "--spacing must be > 0"
        )

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print()
    print("=== configuration ===")
    print(f"input : {args.input}")
    print(f"output: {args.output}")
    print(f"fps   : {args.fps}")
    print(f"device: {device}")

    # --------------------------------------------------------
    # Font
    # --------------------------------------------------------

    font = ImageFont.truetype(
        args.font,
        args.font_size,
    )

    caption_path = Path(
        args.captions,
    )

    # ========================================================
    # PASS 1
    # Semantic extraction
    # ========================================================

    if args.reuse_captions:
        if not caption_path.exists():
            raise RuntimeError(
                "caption file does not exist: "
                f"{caption_path}"
            )

        print()
        print(
            f"loading captions: "
            f"{caption_path}"
        )

        with caption_path.open(
            "r",
            encoding="utf-8",
        ) as f:
            captions = json.load(
                f,
            )

    else:
        generator = CaptionGenerator(
            model_name=args.model,
            device=device,
        )

        captions = extract_captions(
            input_path=args.input,
            caption_interval=(
                args.caption_interval
            ),
            caption_generator=generator,
            max_seconds=args.max_seconds,
        )

        with caption_path.open(
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                captions,
                f,
                indent=2,
                ensure_ascii=False,
            )

        print()
        print(
            f"saved captions: "
            f"{caption_path}"
        )

        # Model is no longer required during rendering.
        del generator

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not captions:
        raise RuntimeError(
            "no captions generated"
        )

    # ========================================================
    # PASS 2
    # Semantic typography rendering
    # ========================================================

    render_video(
        input_path=args.input,
        output_path=args.output,
        captions=captions,
        font=font,
        threshold=args.threshold,
        spacing=args.spacing,
        min_contour_length=(
            args.min_contour_length
        ),
        blur=args.blur,
        output_fps=args.fps,
        max_frames=args.max_frames,
        max_seconds=args.max_seconds,
    )

    print()
    print(
        f"saved video: "
        f"{args.output}"
    )

    print(
        "audio: none"
    )


if __name__ == "__main__":
    main()