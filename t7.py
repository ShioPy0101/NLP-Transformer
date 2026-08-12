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


# ------------------------------------------------------------
# Text rendering
# ------------------------------------------------------------

def draw_rotated_char(canvas, char, font, x, y, angle):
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


# ------------------------------------------------------------
# BLIP
# ------------------------------------------------------------

class CaptionGenerator:
    def __init__(self, model_name, device):
        print(f"loading caption model: {model_name}")
        print(f"device: {device}")

        self.device = device

        self.processor = BlipProcessor.from_pretrained(
            model_name
        )

        self.model = BlipForConditionalGeneration.from_pretrained(
            model_name
        )

        self.model.to(device)
        self.model.eval()

    @torch.inference_mode()
    def generate(self, frame_bgr):
        # OpenCV BGR -> PIL RGB
        frame_rgb = cv2.cvtColor(
            frame_bgr,
            cv2.COLOR_BGR2RGB,
        )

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

        caption = self.processor.decode(
            generated[0],
            skip_special_tokens=True,
        )

        return caption.strip()


# ------------------------------------------------------------
# Pass 1: video -> captions
# ------------------------------------------------------------

def extract_captions(
    input_path,
    caption_interval,
    caption_generator,
):
    cap = cv2.VideoCapture(input_path)

    if not cap.isOpened():
        raise RuntimeError(
            f"cannot open video: {input_path}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        raise RuntimeError("invalid FPS")

    frame_count = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    duration = frame_count / fps

    captions = []

    timestamp = 0.0

    print()
    print("=== caption extraction ===")

    while timestamp < duration:
        frame_number = int(timestamp * fps)

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_number,
        )

        ok, frame = cap.read()

        if not ok:
            break

        caption = caption_generator.generate(
            frame
        )

        item = {
            "time": round(timestamp, 3),
            "frame": frame_number,
            "caption": caption,
        }

        captions.append(item)

        print(
            f"[{timestamp:7.2f}s] {caption}"
        )

        timestamp += caption_interval

    cap.release()

    return captions


# ------------------------------------------------------------
# Caption lookup
# ------------------------------------------------------------

def get_caption_at_time(
    captions,
    current_time,
):
    """
    現在時刻より前で一番新しいcaptionを採用。
    """

    result = captions[0]["caption"]

    for item in captions:
        if item["time"] <= current_time:
            result = item["caption"]
        else:
            break

    return result


# ------------------------------------------------------------
# Frame processing
# ------------------------------------------------------------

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

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY,
    )

    if blur > 1:
        blur_size = blur

        if blur_size % 2 == 0:
            blur_size += 1

        gray = cv2.GaussianBlur(
            gray,
            (blur_size, blur_size),
            0,
        )

    _, binary = cv2.threshold(
        gray,
        threshold,
        255,
        cv2.THRESH_BINARY,
    )

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_NONE,
    )

    contours = sorted(
        contours,
        key=lambda c: cv2.arcLength(c, True),
        reverse=True,
    )

    canvas = Image.new(
        "RGB",
        (width, height),
        "black",
    )

    #
    # Caption itself becomes the visual material.
    #
    # Example:
    #
    #   a person walking on a street
    #
    # becomes:
    #
    #   a · person · walking · on · a · street · ...
    #
    text_stream = (
        caption.replace(" ", " · ")
        + " · "
    )

    if not text_stream.strip():
        text_stream = "unknown · "

    char_index = 0

    for contour in contours:
        contour_length = cv2.arcLength(
            contour,
            True,
        )

        if contour_length < min_contour_length:
            continue

        points = contour[:, 0, :]

        accumulated = 0.0

        for i in range(1, len(points)):
            x1, y1 = points[i - 1]
            x2, y2 = points[i]

            dx = float(x2 - x1)
            dy = float(y2 - y1)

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
                char_index % len(text_stream)
            ]

            char_index += 1

            draw_rotated_char(
                canvas,
                char,
                font,
                int(x2),
                int(y2),
                angle,
            )

    return cv2.cvtColor(
        np.array(canvas),
        cv2.COLOR_RGB2BGR,
    )


# ------------------------------------------------------------
# Pass 2: render video
# ------------------------------------------------------------

def render_video(
    input_path,
    output_path,
    captions,
    font,
    threshold,
    spacing,
    min_contour_length,
    blur,
    max_frames,
):
    cap = cv2.VideoCapture(
        input_path
    )

    if not cap.isOpened():
        raise RuntimeError(
            f"cannot open: {input_path}"
        )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    width = int(
        cap.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    height = int(
        cap.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    total_frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(
            *"mp4v"
        ),
        fps,
        (width, height),
    )

    if not writer.isOpened():
        raise RuntimeError(
            f"cannot create output: {output_path}"
        )

    frame_index = 0

    print()
    print("=== rendering ===")

    while True:
        ok, frame = cap.read()

        if not ok:
            break

        if (
            max_frames > 0
            and frame_index >= max_frames
        ):
            break

        current_time = (
            frame_index / fps
        )

        caption = get_caption_at_time(
            captions,
            current_time,
        )

        rendered = render_frame(
            frame=frame,
            font=font,
            caption=caption,
            threshold=threshold,
            spacing=spacing,
            min_contour_length=min_contour_length,
            blur=blur,
        )

        writer.write(
            rendered
        )

        frame_index += 1

        if frame_index % 10 == 0:
            print(
                f"\r"
                f"{frame_index}/{total_frames} "
                f"({current_time:.2f}s) "
                f"{caption[:50]}",
                end="",
                flush=True,
            )

    print()

    cap.release()
    writer.release()


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True,
    )

    parser.add_argument(
        "--output",
        required=True,
    )

    parser.add_argument(
        "--font",
        required=True,
    )

    parser.add_argument(
        "--font-size",
        type=int,
        default=14,
    )

    parser.add_argument(
        "--threshold",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--spacing",
        type=float,
        default=11,
    )

    parser.add_argument(
        "--min-contour-length",
        type=float,
        default=80,
    )

    parser.add_argument(
        "--blur",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--caption-interval",
        type=float,
        default=2.0,
        help="何秒ごとに画像キャプションを生成するか",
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
        help="既存captions.jsonを使いBLIP処理を省略",
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
    )

    args = parser.parse_args()

    # CUDAがあれば利用
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    font = ImageFont.truetype(
        args.font,
        args.font_size,
    )

    caption_path = Path(
        args.captions
    )

    # --------------------------------------------------------
    # Pass 1
    # --------------------------------------------------------

    if args.reuse_captions:
        print(
            f"loading captions: {caption_path}"
        )

        with caption_path.open(
            "r",
            encoding="utf-8",
        ) as f:
            captions = json.load(f)

    else:
        generator = CaptionGenerator(
            args.model,
            device,
        )

        captions = extract_captions(
            args.input,
            args.caption_interval,
            generator,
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

        print(
            f"saved captions: {caption_path}"
        )

        # RenderingではBLIPを使わないのでVRAM解放
        del generator

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not captions:
        raise RuntimeError(
            "no captions generated"
        )

    # --------------------------------------------------------
    # Pass 2
    # --------------------------------------------------------

    render_video(
        input_path=args.input,
        output_path=args.output,
        captions=captions,
        font=font,
        threshold=args.threshold,
        spacing=args.spacing,
        min_contour_length=args.min_contour_length,
        blur=args.blur,
        max_frames=args.max_frames,
    )

    print()
    print(
        f"saved video: {args.output}"
    )
    print(
        "output contains video only; "
        "input audio is not copied."
    )


if __name__ == "__main__":
    main()