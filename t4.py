#!/usr/bin/env python3

import argparse

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)

    parser.add_argument(
        "--text",
        default="language model token attention latent generation "
    )

    parser.add_argument("--font", required=True)
    parser.add_argument("--font-size", type=int, default=14)
    parser.add_argument("--threshold", type=int, default=128)

    parser.add_argument(
        "--line-gap",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--invert",
        action="store_true",
    )

    args = parser.parse_args()

    # -------------------------
    # 元画像
    # -------------------------

    src = cv2.imread(args.input)

    if src is None:
        raise RuntimeError(f"cannot read: {args.input}")

    height, width = src.shape[:2]

    gray = cv2.cvtColor(
        src,
        cv2.COLOR_BGR2GRAY,
    )

    threshold_type = (
        cv2.THRESH_BINARY_INV
        if args.invert
        else cv2.THRESH_BINARY
    )

    _, mask = cv2.threshold(
        gray,
        args.threshold,
        255,
        threshold_type,
    )

    # -------------------------
    # テキストレイヤー
    # -------------------------

    text_layer = Image.new(
        "L",
        (width, height),
        0,
    )

    draw = ImageDraw.Draw(text_layer)

    font = ImageFont.truetype(
        args.font,
        args.font_size,
    )

    text = args.text

    # 空白を入れず連続させたいならここを変更
    stream = (text + " ") * 10000

    bbox = draw.textbbox(
        (0, 0),
        "Ag",
        font=font,
    )

    line_height = (
        bbox[3] - bbox[1]
        + args.line_gap
    )

    char_bbox = draw.textbbox(
        (0, 0),
        "M",
        font=font,
    )

    char_width = max(
        1,
        char_bbox[2] - char_bbox[0],
    )

    chars_per_line = (
        width // char_width
        + 20
    )

    cursor = 0

    for y in range(
        -line_height,
        height + line_height,
        line_height,
    ):
        line = stream[
            cursor:
            cursor + chars_per_line
        ]

        draw.text(
            (0, y),
            line,
            font=font,
            fill=255,
        )

        cursor += chars_per_line

    text_np = np.array(text_layer)

    # -------------------------
    # 二値マスクと合成
    # -------------------------

    result = cv2.bitwise_and(
        text_np,
        mask,
    )

    cv2.imwrite(
        args.output,
        result,
    )

    print(
        f"saved: {args.output}"
    )


if __name__ == "__main__":
    main()