from __future__ import annotations

import argparse
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class RenderConfig:
    cell_size: int
    fps: int
    frames_per_token: int
    normalize: str
    percentile: float
    invert: bool
    max_width: int
    max_height: int
    show_text: bool


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def clean_token(tokenizer, token_id: int) -> str:
    # tokenizer内部表現の Ġ などを直接表示せず、人間向け文字列へ戻す。
    return tokenizer.decode([token_id], clean_up_tokenization_spaces=False)


def sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
) -> int:
    logits = logits.float()

    if temperature <= 0:
        return int(torch.argmax(logits).item())

    logits = logits / temperature

    if top_k > 0:
        k = min(top_k, logits.numel())
        threshold = torch.topk(logits, k).values[-1]
        logits = torch.where(
            logits < threshold,
            torch.tensor(float("-inf"), device=logits.device),
            logits,
        )

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)

        remove = cumulative > top_p
        if remove.numel() > 1:
            remove[1:] = remove[:-1].clone()
        remove[0] = False

        sorted_logits[remove] = float("-inf")

        filtered = torch.full_like(logits, float("-inf"))
        filtered.scatter_(0, sorted_indices, sorted_logits)
        logits = filtered

    probs = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


def nearest_square_shape(n: int) -> tuple[int, int]:
    if n <= 0:
        return 1, 1

    h = int(math.sqrt(n))
    while h > 1 and n % h != 0:
        h -= 1

    if h > 1:
        return h, n // h

    w = math.ceil(math.sqrt(n))
    h = math.ceil(n / w)
    return h, w


def tensor_to_matrix(tensor: torch.Tensor) -> np.ndarray:
    """
    任意shapeを2D行列にする。

    2D     -> そのまま
    1D     -> できるだけ正方形にreshape
    3D以上 -> 先頭以外をflattenして2D化

    hidden stateなど1Dの場合、余白はNaNで埋める。
    """
    x = tensor.detach().float().cpu().numpy()

    x = np.squeeze(x)

    if x.ndim == 0:
        return x.reshape(1, 1)

    if x.ndim == 1:
        h, w = nearest_square_shape(x.size)
        out = np.full((h, w), np.nan, dtype=np.float32)
        out.flat[: x.size] = x
        return out

    if x.ndim == 2:
        return x.astype(np.float32)

    return x.reshape(x.shape[0], -1).astype(np.float32)


def normalize_matrix(
    matrix: np.ndarray,
    mode: str,
    percentile: float,
) -> np.ndarray:
    """
    0..255 uint8へ正規化。

    signed:
        0を128付近に固定し、正負を対称に表現。
    minmax:
        frame内min/maxを0..255へ。
    percentile:
        外れ値をpercentileでclipしてminmax。
    """
    x = matrix.astype(np.float32, copy=True)
    valid = np.isfinite(x)

    if not np.any(valid):
        return np.zeros_like(x, dtype=np.uint8)

    values = x[valid]

    if mode == "signed":
        scale = np.percentile(np.abs(values), percentile)
        if scale <= 1e-12:
            scale = 1.0
        x = np.clip(x, -scale, scale)
        x = (x / scale + 1.0) * 127.5

    elif mode == "percentile":
        low = np.percentile(values, 100.0 - percentile)
        high = np.percentile(values, percentile)
        if high - low <= 1e-12:
            high = low + 1.0
        x = np.clip(x, low, high)
        x = (x - low) / (high - low) * 255.0

    elif mode == "minmax":
        low = float(np.min(values))
        high = float(np.max(values))
        if high - low <= 1e-12:
            high = low + 1.0
        x = (x - low) / (high - low) * 255.0

    else:
        raise ValueError(f"unknown normalization: {mode}")

    x[~valid] = 0
    return np.clip(x, 0, 255).astype(np.uint8)


def resize_cells(gray: np.ndarray, cell_size: int) -> Image.Image:
    image = Image.fromarray(gray, mode="L")
    if cell_size != 1:
        image = image.resize(
            (
                image.width * cell_size,
                image.height * cell_size,
            ),
            resample=Image.Resampling.NEAREST,
        )
    return image.convert("RGB")


def fit_to_max_size(
    image: Image.Image,
    max_width: int,
    max_height: int,
) -> Image.Image:
    """
    セルのピクセル感をなるべく維持しつつ、
    動画として巨大すぎる場合だけ縮小する。
    """
    if max_width <= 0 and max_height <= 0:
        return image

    limit_w = max_width if max_width > 0 else image.width
    limit_h = max_height if max_height > 0 else image.height

    scale = min(
        1.0,
        limit_w / image.width,
        limit_h / image.height,
    )

    if scale >= 1.0:
        return image

    return image.resize(
        (
            max(1, int(image.width * scale)),
            max(1, int(image.height * scale)),
        ),
        resample=Image.Resampling.NEAREST,
    )


def add_caption(
    image: Image.Image,
    title: str,
    generated_text: str,
) -> Image.Image:
    caption_height = 92

    out = Image.new(
        "RGB",
        (image.width, image.height + caption_height),
        "black",
    )
    out.paste(image, (0, 0))

    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default()

    draw.text(
        (12, image.height + 10),
        title,
        fill="white",
        font=font,
    )

    display = generated_text.replace("\n", " ")
    if len(display) > 100:
        display = "..." + display[-97:]

    draw.text(
        (12, image.height + 42),
        display,
        fill="white",
        font=font,
    )

    return out


def even_dimensions(image: Image.Image) -> Image.Image:
    """
    H.264/yuv420p用に幅・高さを偶数にする。
    """
    width = image.width + image.width % 2
    height = image.height + image.height % 2

    if (width, height) == image.size:
        return image

    out = Image.new("RGB", (width, height), "black")
    out.paste(image, (0, 0))
    return out


class FFmpegWriter:
    def __init__(
        self,
        output_path: Path,
        width: int,
        height: int,
        fps: int,
        codec: str,
        crf: int,
    ):
        output_path.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            codec,
        ]

        if codec in {"libx264", "libx265"}:
            cmd += [
                "-crf",
                str(crf),
                "-pix_fmt",
                "yuv420p",
            ]

        cmd.append(str(output_path))

        self.process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
        )

    def write(self, image: Image.Image) -> None:
        if self.process.stdin is None:
            raise RuntimeError("ffmpeg stdin is unavailable")
        self.process.stdin.write(np.asarray(image, dtype=np.uint8).tobytes())

    def close(self) -> None:
        if self.process.stdin is not None:
            self.process.stdin.close()
        return_code = self.process.wait()
        if return_code != 0:
            raise RuntimeError(f"ffmpeg exited with {return_code}")


def select_tensor(
    tensor_type: str,
    model,
    outputs,
    layer: int,
    head: int,
) -> torch.Tensor:
    """
    描画対象を選ぶ。

    weight:
        指定Transformer layerの代表的な2D weight。
        モデルごとの差を吸収するため、layer名に近いweightを検索する。

    hidden:
        指定layerの「現在の末尾token」のhidden vector。

    hidden-all:
        指定layerについて全context token × hidden dimension。

    attention:
        指定layer/headのattention matrix。

    attention-mean:
        指定layerの全head平均attention matrix。

    logits:
        現在stepのvocabulary logits。
    """
    if tensor_type == "hidden":
        hidden_states = outputs.hidden_states
        if hidden_states is None:
            raise RuntimeError("hidden_states are unavailable")
        layer_index = normalize_layer_index(layer, len(hidden_states))
        return hidden_states[layer_index][0, -1]

    if tensor_type == "hidden-all":
        hidden_states = outputs.hidden_states
        if hidden_states is None:
            raise RuntimeError("hidden_states are unavailable")
        layer_index = normalize_layer_index(layer, len(hidden_states))
        return hidden_states[layer_index][0]

    if tensor_type in {"attention", "attention-mean"}:
        attentions = outputs.attentions
        if attentions is None:
            raise RuntimeError(
                "attentions are unavailable. "
                "Try a model/Transformers configuration supporting output_attentions=True."
            )

        layer_index = normalize_layer_index(layer, len(attentions))
        attn = attentions[layer_index][0]  # [heads, seq, seq]

        if tensor_type == "attention-mean":
            return attn.mean(dim=0)

        head_index = normalize_layer_index(head, attn.shape[0])
        return attn[head_index]

    if tensor_type == "logits":
        return outputs.logits[0, -1]

    if tensor_type == "weight":
        return find_layer_weight(model, layer)

    raise ValueError(f"unknown tensor type: {tensor_type}")


def normalize_layer_index(index: int, size: int) -> int:
    if index < 0:
        index = size + index

    if not (0 <= index < size):
        raise IndexError(
            f"index {index} is out of range for size {size}"
        )
    return index


def find_layer_weight(model, requested_layer: int) -> torch.Tensor:
    """
    モデル固有クラスへ依存せず、
    Transformer blockっぽい名前の2D weightを拾う簡易実装。

    例:
      transformer.h.0.attn.c_attn.weight
      model.layers.0.self_attn.q_proj.weight

    --weight-name を使いたい場合は今後ここを拡張可能。
    """
    candidates: list[tuple[str, torch.Tensor]] = []

    layer_markers = (
        f".h.{requested_layer}.",
        f".layers.{requested_layer}.",
        f".layer.{requested_layer}.",
        f".block.{requested_layer}.",
    )

    for name, parameter in model.named_parameters():
        if parameter.ndim != 2:
            continue
        if any(marker in name for marker in layer_markers):
            candidates.append((name, parameter))

    if not candidates:
        # 最低限、全2D weightの中からlayer番号順相当で選べるようfallback。
        all_weights = [
            (name, parameter)
            for name, parameter in model.named_parameters()
            if parameter.ndim == 2
        ]

        if not all_weights:
            raise RuntimeError("No 2D weights were found in the model.")

        index = requested_layer
        if index < 0:
            index = len(all_weights) + index
        index = max(0, min(index, len(all_weights) - 1))

        name, tensor = all_weights[index]
        print(f"[weight fallback] {name} {tuple(tensor.shape)}")
        return tensor

    name, tensor = candidates[0]
    print(f"[weight] {name} {tuple(tensor.shape)}")
    return tensor


def render_tensor(
    tensor: torch.Tensor,
    config: RenderConfig,
    title: str,
    generated_text: str,
) -> Image.Image:
    matrix = tensor_to_matrix(tensor)

    gray = normalize_matrix(
        matrix,
        mode=config.normalize,
        percentile=config.percentile,
    )

    if config.invert:
        gray = 255 - gray

    image = resize_cells(
        gray,
        cell_size=config.cell_size,
    )

    image = fit_to_max_size(
        image,
        max_width=config.max_width,
        max_height=config.max_height,
    )

    if config.show_text:
        image = add_caption(
            image,
            title=title,
            generated_text=generated_text,
        )

    return even_dimensions(image)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Transformer内部tensorを「1要素=N×Npx」で描画し、"
            "自己回帰生成と同期した動画として出力する。"
        )
    )

    parser.add_argument(
        "prompt",
        nargs="?",
        default="お客様に警戒警備のお願いです",
    )

    parser.add_argument(
        "--model",
        default="rinna/japanese-gpt2-small",
    )

    parser.add_argument(
        "--tensor",
        choices=[
            "weight",
            "hidden",
            "hidden-all",
            "attention",
            "attention-mean",
            "logits",
        ],
        default="hidden-all",
    )

    parser.add_argument(
        "--layer",
        type=int,
        default=-1,
        help="hidden/attention layer。-1は最後。",
    )

    parser.add_argument(
        "--head",
        type=int,
        default=0,
        help="attention head番号。",
    )

    parser.add_argument(
        "--cell-size",
        type=int,
        default=2,
        help="tensor 1要素を何px四方にするか。",
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=40,
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.95,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=40,
    )

    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
    )

    parser.add_argument(
        "--fps",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--frames-per-token",
        type=int,
        default=6,
        help="同じtensor frameを何video frame保持するか。",
    )

    parser.add_argument(
        "--normalize",
        choices=[
            "signed",
            "minmax",
            "percentile",
        ],
        default="signed",
    )

    parser.add_argument(
        "--percentile",
        type=float,
        default=99.5,
    )

    parser.add_argument(
        "--invert",
        action="store_true",
    )

    parser.add_argument(
        "--show-text",
        action="store_true",
        help="動画下部に生成中テキストを表示。",
    )

    parser.add_argument(
        "--max-width",
        type=int,
        default=3840,
        help="0なら制限なし。",
    )

    parser.add_argument(
        "--max-height",
        type=int,
        default=2160,
        help="0なら制限なし。",
    )

    parser.add_argument(
        "--device",
        choices=[
            "auto",
            "cpu",
            "cuda",
            "mps",
        ],
        default="auto",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("transformer_tensor.mp4"),
    )

    parser.add_argument(
        "--codec",
        default="libx264",
    )

    parser.add_argument(
        "--crf",
        type=int,
        default=18,
    )

    parser.add_argument(
        "--save-png-dir",
        type=Path,
        default=None,
        help="指定時は各token stepのPNGも保存。",
    )

    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    if args.cell_size <= 0:
        raise ValueError("--cell-size must be >= 1")
    if args.frames_per_token <= 0:
        raise ValueError("--frames-per-token must be >= 1")
    if args.fps <= 0:
        raise ValueError("--fps must be >= 1")

    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

    device = resolve_device(args.device)
    print(f"device={device}")
    print(f"loading model: {args.model}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        use_fast=False,
    )

    tokenizer.do_lower_case = True

    # output_attentionsが使えるモデルではeager attentionの方が扱いやすい。
    # 未対応モデルでは通常ロードへfallbackする。
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            attn_implementation="eager",
        )
    except (TypeError, ValueError):
        model = AutoModelForCausalLM.from_pretrained(args.model)

    model.to(device)
    model.eval()

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    config = RenderConfig(
        cell_size=args.cell_size,
        fps=args.fps,
        frames_per_token=args.frames_per_token,
        normalize=args.normalize,
        percentile=args.percentile,
        invert=args.invert,
        max_width=args.max_width,
        max_height=args.max_height,
        show_text=args.show_text,
    )

    encoded = tokenizer(
        args.prompt,
        return_tensors="pt",
    )

    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    generated_text = args.prompt

    writer: FFmpegWriter | None = None

    if args.save_png_dir is not None:
        args.save_png_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    try:
        for step in range(args.max_new_tokens):
            with torch.inference_mode():
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                    output_attentions=(
                        args.tensor in {
                            "attention",
                            "attention-mean",
                        }
                    ),
                    use_cache=False,
                    return_dict=True,
                )

            tensor = select_tensor(
                tensor_type=args.tensor,
                model=model,
                outputs=outputs,
                layer=args.layer,
                head=args.head,
            )

            logits = outputs.logits[0, -1]

            next_token_id = sample_next_token(
                logits=logits,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
            )

            token_text = clean_token(
                tokenizer,
                next_token_id,
            )

            title = (
                f"step={step:03d} "
                f"tensor={args.tensor} "
                f"layer={args.layer} "
                f"shape={tuple(tensor.shape)} "
                f"next={token_text!r}"
            )

            image = render_tensor(
                tensor=tensor,
                config=config,
                title=title,
                generated_text=generated_text + token_text,
            )

            if writer is None:
                writer = FFmpegWriter(
                    output_path=args.output,
                    width=image.width,
                    height=image.height,
                    fps=args.fps,
                    codec=args.codec,
                    crf=args.crf,
                )

                print(
                    f"video={image.width}x{image.height} "
                    f"{args.fps}fps "
                    f"cell={args.cell_size}px"
                )

            if args.save_png_dir is not None:
                image.save(
                    args.save_png_dir
                    / f"frame_{step:05d}.png"
                )

            for _ in range(args.frames_per_token):
                writer.write(image)

            print(
                f"[{step + 1}/{args.max_new_tokens}] "
                f"{token_text!r}"
            )

            next_tensor = torch.tensor(
                [[next_token_id]],
                dtype=input_ids.dtype,
                device=device,
            )

            input_ids = torch.cat(
                [input_ids, next_tensor],
                dim=1,
            )

            if attention_mask is not None:
                attention_mask = torch.cat(
                    [
                        attention_mask,
                        torch.ones(
                            (attention_mask.shape[0], 1),
                            dtype=attention_mask.dtype,
                            device=device,
                        ),
                    ],
                    dim=1,
                )

            generated_text += token_text

            if (
                tokenizer.eos_token_id is not None
                and next_token_id == tokenizer.eos_token_id
            ):
                print("EOS")
                break

    finally:
        if writer is not None:
            writer.close()

    print()
    print("=== generated text ===")
    print(generated_text)
    print()
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()