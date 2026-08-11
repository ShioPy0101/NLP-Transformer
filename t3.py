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
class GlobalNorm:
    mode: str
    low: float
    high: float


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_tokenizer(model_name: str):
    # rinna/japanese-gpt2-* は SentencePiece slow tokenizer を使う。
    # 他モデルでも slow が無ければ通常ロードへフォールバックする。
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    except Exception as exc:
        print(f"[tokenizer slow fallback] {type(exc).__name__}: {exc}")
        tokenizer = AutoTokenizer.from_pretrained(model_name)

    if hasattr(tokenizer, "do_lower_case"):
        tokenizer.do_lower_case = True

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer


def sample_next_token(logits: torch.Tensor, temperature: float, top_k: int, top_p: float) -> int:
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
    return int(torch.multinomial(probs, 1).item())


def normalize_layer_index(index: int, size: int) -> int:
    if index < 0:
        index = size + index
    if not 0 <= index < size:
        raise IndexError(f"layer/head index {index} out of range for size={size}")
    return index


def select_tensor(tensor_type: str, model, outputs, layer: int, head: int) -> torch.Tensor:
    if tensor_type == "hidden":
        hs = outputs.hidden_states
        li = normalize_layer_index(layer, len(hs))
        return hs[li][0, -1]

    if tensor_type == "hidden-all":
        hs = outputs.hidden_states
        li = normalize_layer_index(layer, len(hs))
        return hs[li][0]

    if tensor_type in {"attention", "attention-mean"}:
        attns = outputs.attentions
        if attns is None:
            raise RuntimeError("output_attentions=True did not return attentions")
        li = normalize_layer_index(layer, len(attns))
        attn = attns[li][0]
        if tensor_type == "attention-mean":
            return attn.mean(dim=0)
        hi = normalize_layer_index(head, attn.shape[0])
        return attn[hi]

    if tensor_type == "logits":
        return outputs.logits[0, -1]

    if tensor_type == "weight":
        return find_layer_weight(model, layer)

    raise ValueError(tensor_type)


def find_layer_weight(model, requested_layer: int) -> torch.Tensor:
    markers = (
        f".h.{requested_layer}.",
        f".layers.{requested_layer}.",
        f".layer.{requested_layer}.",
        f".block.{requested_layer}.",
    )
    candidates = [
        (name, p)
        for name, p in model.named_parameters()
        if p.ndim == 2 and any(m in name for m in markers)
    ]
    if candidates:
        name, tensor = candidates[0]
        print(f"[weight] {name} {tuple(tensor.shape)}")
        return tensor

    all_weights = [(name, p) for name, p in model.named_parameters() if p.ndim == 2]
    if not all_weights:
        raise RuntimeError("No 2D model weights found")
    i = requested_layer if requested_layer >= 0 else len(all_weights) + requested_layer
    i = max(0, min(i, len(all_weights) - 1))
    name, tensor = all_weights[i]
    print(f"[weight fallback] {name} {tuple(tensor.shape)}")
    return tensor


def nearest_square_shape(n: int) -> tuple[int, int]:
    w = math.ceil(math.sqrt(max(1, n)))
    h = math.ceil(n / w)
    return h, w


def tensor_to_matrix(tensor: torch.Tensor) -> np.ndarray:
    x = np.squeeze(tensor.detach().float().cpu().numpy())
    if x.ndim == 0:
        return x.reshape(1, 1).astype(np.float32)
    if x.ndim == 1:
        h, w = nearest_square_shape(x.size)
        out = np.full((h, w), np.nan, dtype=np.float32)
        out.flat[: x.size] = x
        return out
    if x.ndim == 2:
        return x.astype(np.float32)
    return x.reshape(x.shape[0], -1).astype(np.float32)


def calculate_global_norm(matrices: list[np.ndarray], mode: str, percentile: float) -> GlobalNorm:
    # 作品モードでは全stepで同じレンジを使う。
    values = np.concatenate([m[np.isfinite(m)].reshape(-1) for m in matrices])
    if values.size == 0:
        return GlobalNorm(mode, -1.0, 1.0)

    if mode == "signed":
        scale = float(np.percentile(np.abs(values), percentile))
        if scale <= 1e-12:
            scale = 1.0
        return GlobalNorm(mode, -scale, scale)

    if mode == "percentile":
        low = float(np.percentile(values, 100.0 - percentile))
        high = float(np.percentile(values, percentile))
    elif mode == "minmax":
        low = float(values.min())
        high = float(values.max())
    else:
        raise ValueError(mode)

    if high - low <= 1e-12:
        high = low + 1.0
    return GlobalNorm(mode, low, high)


def apply_global_norm(matrix: np.ndarray, norm: GlobalNorm, invert: bool) -> np.ndarray:
    x = matrix.astype(np.float32, copy=True)
    valid = np.isfinite(x)
    x = np.clip(x, norm.low, norm.high)
    x = (x - norm.low) / (norm.high - norm.low) * 255.0
    x[~valid] = 0
    x = np.clip(x, 0, 255).astype(np.uint8)
    return 255 - x if invert else x


def flash_last_row(gray: np.ndarray, amount: float) -> np.ndarray:
    if gray.ndim != 2 or gray.shape[0] == 0 or amount <= 0:
        return gray
    out = gray.copy()
    row = out[-1].astype(np.float32)
    out[-1] = np.clip(row + (255.0 - row) * amount, 0, 255).astype(np.uint8)
    return out


def matrix_image(gray: np.ndarray, cell_size: int) -> Image.Image:
    image = Image.fromarray(gray, mode="L")
    if cell_size != 1:
        image = image.resize(
            (image.width * cell_size, image.height * cell_size),
            resample=Image.Resampling.NEAREST,
        )
    return image.convert("RGB")


def contain_nearest(image: Image.Image, max_w: int, max_h: int) -> Image.Image:
    if image.width <= max_w and image.height <= max_h:
        return image
    scale = min(max_w / image.width, max_h / image.height)
    return image.resize(
        (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
        resample=Image.Resampling.NEAREST,
    )


def resolve_font_path(font_family: str, font_path: Path | None) -> Path:
    if font_path is not None:
        if not font_path.exists():
            raise FileNotFoundError(f"font file not found: {font_path}")
        return font_path

    try:
        result = subprocess.run(
            ["fc-match", "-f", "%{file}", font_family],
            check=True,
            capture_output=True,
            text=True,
        )
        matched = Path(result.stdout.strip())
        if matched.exists():
            print(f"[font] {font_family} -> {matched}")
            return matched
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass

    raise RuntimeError(
        f"Font '{font_family}' could not be resolved. "
        "Install it for fontconfig or pass --text-font /path/to/font.otf"
    )


def wrap_text_by_pixels(text: str, font: ImageFont.FreeTypeFont, max_width: int) -> str:
    if not text:
        return ""

    # 日本語を含むため、空白単位ではなく文字単位で確実に折り返す。
    lines: list[str] = []
    current = ""

    for ch in text:
        if ch == "\n":
            lines.append(current)
            current = ""
            continue

        candidate = current + ch
        left, top, right, bottom = font.getbbox(candidate)
        if current and (right - left) > max_width:
            lines.append(current)
            current = ch
        else:
            current = candidate

    if current or not lines:
        lines.append(current)

    return "\n".join(lines)


def render_centered_text_canvas(
    text: str,
    canvas_w: int,
    canvas_h: int,
    font: ImageFont.FreeTypeFont,
    max_width_ratio: float,
    line_spacing: int,
) -> Image.Image:
    canvas = Image.new("RGB", (canvas_w, canvas_h), "black")
    draw = ImageDraw.Draw(canvas)

    max_width = max(1, int(canvas_w * max_width_ratio))
    wrapped = wrap_text_by_pixels(text, font, max_width)

    # anchor="mm" + align="center" で画面の幾何学的中央へ配置。
    draw.multiline_text(
        (canvas_w // 2, canvas_h // 2),
        wrapped,
        fill="white",
        font=font,
        anchor="mm",
        align="center",
        spacing=line_spacing,
    )
    return canvas


def compose_canvas(
    matrix_img: Image.Image,
    canvas_w: int,
    canvas_h: int,
    text: str,
    title: str,
    show_text: bool,
    margin: int,
) -> Image.Image:
    canvas = Image.new("RGB", (canvas_w, canvas_h), "black")
    usable_h = canvas_h - (110 if show_text else 0) - 2 * margin
    usable_w = canvas_w - 2 * margin
    matrix_img = contain_nearest(matrix_img, usable_w, usable_h)

    x = (canvas_w - matrix_img.width) // 2
    y = (usable_h - matrix_img.height) // 2 + margin
    canvas.paste(matrix_img, (x, y))

    if show_text:
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default()
        display = text.replace("\n", " ")
        if len(display) > 140:
            display = "..." + display[-137:]
        draw.text((margin, canvas_h - 82), title, fill="white", font=font)
        draw.text((margin, canvas_h - 48), display, fill="white", font=font)

    return canvas


class FFmpegWriter:
    def __init__(self, path: Path, width: int, height: int, fps: int, codec: str, crf: int):
        path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}",
            "-r", str(fps),
            "-i", "-",
            "-an",
            "-c:v", codec,
        ]
        if codec in {"libx264", "libx265"}:
            cmd += ["-crf", str(crf), "-pix_fmt", "yuv420p"]
        cmd.append(str(path))
        self.process = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, image: Image.Image) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(np.asarray(image, dtype=np.uint8).tobytes())

    def close(self) -> None:
        if self.process.stdin:
            self.process.stdin.close()
        code = self.process.wait()
        if code != 0:
            raise RuntimeError(f"ffmpeg exited with {code}")


def forward_for_prefix(model, input_ids, attention_mask, tensor_type: str):
    with torch.inference_mode():
        return model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            output_attentions=tensor_type in {"attention", "attention-mean"},
            use_cache=False,
            return_dict=True,
        )


def generate_token_ids(model, tokenizer, prompt: str, device: str, steps: int, temperature: float, top_k: int, top_p: float):
    encoded = tokenizer(prompt, return_tensors="pt")
    ids = encoded["input_ids"].to(device)
    mask = encoded.get("attention_mask")
    if mask is not None:
        mask = mask.to(device)

    generated: list[int] = []
    for step in range(steps):
        outputs = forward_for_prefix(model, ids, mask, "hidden")
        next_id = sample_next_token(outputs.logits[0, -1], temperature, top_k, top_p)
        generated.append(next_id)
        token_text = tokenizer.decode([next_id], clean_up_tokenization_spaces=False)
        print(f"[generate {step + 1}/{steps}] {token_text!r}")

        next_tensor = torch.tensor([[next_id]], dtype=ids.dtype, device=device)
        ids = torch.cat([ids, next_tensor], dim=1)
        if mask is not None:
            mask = torch.cat([mask, torch.ones((mask.shape[0], 1), dtype=mask.dtype, device=device)], dim=1)

        if tokenizer.eos_token_id is not None and next_id == tokenizer.eos_token_id:
            break

    return encoded["input_ids"][0].tolist(), generated


def collect_render_states(model, tokenizer, prompt_ids: list[int], generated_ids: list[int], device: str, tensor_type: str, layer: int, head: int):
    states: list[tuple[np.ndarray, str, str]] = []
    prefix = prompt_ids[:]
    prompt_text = tokenizer.decode(prompt_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    text = prompt_text

    for step, token_id in enumerate(generated_ids):
        prefix.append(token_id)
        ids = torch.tensor([prefix], dtype=torch.long, device=device)
        mask = torch.ones_like(ids)
        outputs = forward_for_prefix(model, ids, mask, tensor_type)
        tensor = select_tensor(tensor_type, model, outputs, layer, head)
        matrix = tensor_to_matrix(tensor)
        token_text = tokenizer.decode([token_id], clean_up_tokenization_spaces=False)
        text += token_text
        title = f"step={step + 1:03d} tensor={tensor_type} layer={layer} shape={tuple(tensor.shape)} token={token_text!r}"
        states.append((matrix, text, title))

    return states


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Transformer tensor art renderer")
    p.add_argument("prompt", nargs="?", default="お客様に警戒警備のお願いです")
    p.add_argument("--model", default="rinna/japanese-gpt2-small")
    p.add_argument("--tensor", choices=["weight", "hidden", "hidden-all", "attention", "attention-mean", "logits"], default="hidden-all")
    p.add_argument("--layer", type=int, default=-1)
    p.add_argument("--head", type=int, default=0)
    p.add_argument("--cell-size", type=int, default=2)
    p.add_argument("--max-new-tokens", type=int, default=40)
    p.add_argument("--temperature", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--frames-per-token", type=int, default=8)
    p.add_argument("--flash-frames", type=int, default=5, help="新しい最終行を白く発光させるframe数")
    p.add_argument("--normalize", choices=["signed", "minmax", "percentile"], default="signed")
    p.add_argument("--percentile", type=float, default=99.5)
    p.add_argument("--invert", action="store_true")
    p.add_argument("--canvas-width", type=int, default=1920)
    p.add_argument("--canvas-height", type=int, default=1080)
    p.add_argument("--margin", type=int, default=64)
    p.add_argument("--show-text", action="store_true")
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--output", type=Path, default=Path("transformer_tensor_art.mp4"))
    p.add_argument("--codec", default="libx264")
    p.add_argument("--crf", type=int, default=16)
    p.add_argument("--save-png-dir", type=Path, default=None)
    p.add_argument(
        "--text-output",
        type=Path,
        default=Path("generated_text_centered.mp4"),
        help="生成中テキストだけを中央寄せで出力する別動画",
    )
    p.add_argument(
        "--no-text-video",
        action="store_true",
        help="中央寄せテキスト動画を出力しない",
    )
    p.add_argument(
        "--text-font-family",
        default="A P-OTF 新ゴ Pr6N",
        help="fontconfigで検索するフォント名",
    )
    p.add_argument(
        "--text-font",
        type=Path,
        default=None,
        help="フォントファイルを直接指定する場合のパス (.otf/.ttf)",
    )
    p.add_argument("--text-font-size", type=int, default=84)
    p.add_argument("--text-max-width", type=float, default=0.82)
    p.add_argument("--text-line-spacing", type=int, default=18)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

    device = resolve_device(args.device)
    print(f"device={device}")
    print(f"loading model: {args.model}")

    tokenizer = load_tokenizer(args.model)
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, attn_implementation="eager")
    except (TypeError, ValueError):
        model = AutoModelForCausalLM.from_pretrained(args.model)
    model.to(device)
    model.eval()

    print("phase 1/3: generating token sequence")
    prompt_ids, generated_ids = generate_token_ids(
        model, tokenizer, args.prompt, device,
        args.max_new_tokens, args.temperature, args.top_k, args.top_p,
    )

    print("phase 2/3: collecting tensor states")
    states = collect_render_states(
        model, tokenizer, prompt_ids, generated_ids, device,
        args.tensor, args.layer, args.head,
    )
    if not states:
        raise RuntimeError("No frames generated")

    matrices = [s[0] for s in states]
    norm = calculate_global_norm(matrices, args.normalize, args.percentile)
    print(f"global normalization: low={norm.low:.6g}, high={norm.high:.6g}")

    if args.save_png_dir:
        args.save_png_dir.mkdir(parents=True, exist_ok=True)

    text_writer = None
    text_font = None
    if not args.no_text_video:
        font_path = resolve_font_path(args.text_font_family, args.text_font)
        text_font = ImageFont.truetype(str(font_path), args.text_font_size)
        text_writer = FFmpegWriter(
            args.text_output, args.canvas_width, args.canvas_height,
            args.fps, args.codec, args.crf,
        )

    print("phase 3/3: rendering video")
    writer = FFmpegWriter(
        args.output, args.canvas_width, args.canvas_height,
        args.fps, args.codec, args.crf,
    )

    try:
        for step, (matrix, text, title) in enumerate(states):
            base = apply_global_norm(matrix, norm, args.invert)

            # 各tokenにつき数frame保持。最初だけ新規行を強く発光させて減衰。
            for local_frame in range(args.frames_per_token):
                if args.tensor == "hidden-all" and local_frame < args.flash_frames:
                    amount = 1.0 - (local_frame / max(1, args.flash_frames))
                    gray = flash_last_row(base, amount)
                else:
                    gray = base

                image = matrix_image(gray, args.cell_size)
                canvas = compose_canvas(
                    image,
                    args.canvas_width,
                    args.canvas_height,
                    text,
                    title,
                    args.show_text,
                    args.margin,
                )
                writer.write(canvas)

                if text_writer is not None and text_font is not None:
                    text_canvas = render_centered_text_canvas(
                        text=text,
                        canvas_w=args.canvas_width,
                        canvas_h=args.canvas_height,
                        font=text_font,
                        max_width_ratio=args.text_max_width,
                        line_spacing=args.text_line_spacing,
                    )
                    text_writer.write(text_canvas)

                if args.save_png_dir and local_frame == 0:
                    canvas.save(args.save_png_dir / f"step_{step + 1:05d}.png")
    finally:
        writer.close()
        if text_writer is not None:
            text_writer.close()

    final_text = states[-1][1]
    print("\n=== generated text ===")
    print(final_text)
    print(f"\nsaved: {args.output}")
    if not args.no_text_video:
        print(f"saved text video: {args.text_output}")


if __name__ == "__main__":
    main()