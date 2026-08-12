#!/usr/bin/env python3

import argparse
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--font", required=True)

    parser.add_argument(
        "--text",
        default="language model token attention latent generation transformer probability"
    )

    parser.add_argument("--font-size", type=int, default=18)
    parser.add_argument("--threshold", type=int, default=128)

    parser.add_argument(
        "--spacing",
        type=float,
        default=18,
        help="文字間隔"
    )

    parser.add_argument(
        "--min-contour-length",
        type=float,
        default=100,
        help="短い輪郭を無視する"
    )

    parser.add_argument(
        "--blur",
        type=int,
        default=5,
        help="輪郭抽出前のGaussian Blur"
    )

    args = parser.parse_args()

    src = cv2.imread(args.input)

    if src is None:
        raise RuntimeError(f"cannot read: {args.input}")

    height, width = src.shape[:2]

    gray = cv2.cvtColor(
        src,
        cv2.COLOR_BGR2GRAY
    )

    # ノイズを減らす
    blur_size = args.blur

    if blur_size % 2 == 0:
        blur_size += 1

    gray = cv2.GaussianBlur(
        gray,
        (blur_size, blur_size),
        0
    )

    # 二値化
    _, binary = cv2.threshold(
        gray,
        args.threshold,
        255,
        cv2.THRESH_BINARY
    )

    # 輪郭抽出
    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_NONE
    )

    # 背景
    canvas = Image.new(
        "RGB",
        (width, height),
        "black"
    )

    font = ImageFont.truetype(
        args.font,
        args.font_size
    )

    text_stream = args.text.replace(" ", " · ") + " · "
    char_index = 0

    # 長い輪郭から描画
    contours = sorted(
        contours,
        key=lambda c: cv2.arcLength(c, True),
        reverse=True
    )

    for contour in contours:

        contour_length = cv2.arcLength(
            contour,
            closed=True
        )

        if contour_length < args.min_contour_length:
            continue

        points = contour[:, 0, :]

        accumulated = 0.0

        for i in range(1, len(points)):

            x1, y1 = points[i - 1]
            x2, y2 = points[i]

            dx = float(x2 - x1)
            dy = float(y2 - y1)

            segment_length = math.sqrt(
                dx * dx + dy * dy
            )

            accumulated += segment_length

            if accumulated < args.spacing:
                continue

            accumulated = 0

            angle = math.degrees(
                math.atan2(dy, dx)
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
                angle
            )

    canvas.save(args.output)

    print(f"saved: {args.output}")


def draw_rotated_char(
    canvas,
    char,
    font,
    x,
    y,
    angle
):
    # 少し大きめの透明キャンバス
    size = font.size * 4

    glyph = Image.new(
        "RGBA",
        (size, size),
        (0, 0, 0, 0)
    )

    draw = ImageDraw.Draw(glyph)

    bbox = draw.textbbox(
        (0, 0),
        char,
        font=font
    )

    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]

    draw.text(
        (
            size // 2 - w // 2,
            size // 2 - h // 2
        ),
        char,
        font=font,
        fill=(255, 255, 255, 255)
    )

    rotated = glyph.rotate(
        -angle,
        resample=Image.Resampling.BICUBIC,
        expand=True
    )

    px = x - rotated.width // 2
    py = y - rotated.height // 2

    canvas.paste(
        rotated,
        (px, py),
        rotated
    )


if __name__ == "__main__":
    main()