from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_CSV = BASE_DIR / "transformer_tree_normal.csv"


def build_prompts_one_char_at_a_time(
    prompt: str,
    prefix_count: int,
) -> list[str]:
    normalized_prompt = prompt.strip()

    if not normalized_prompt:
        return [""]

    if prefix_count <= 0:
        prefix_count = len(normalized_prompt)

    limit = min(prefix_count, len(normalized_prompt))

    return [
        normalized_prompt[:index]
        for index in range(1, limit + 1)
    ]


def build_target_prompts(
    prompt: str,
    prefix_count: int,
) -> list[str]:
    return build_prompts_one_char_at_a_time(
        prompt,
        prefix_count,
    )


def load_model(
    model_name: str,
    device: str,
):
    print(f"モデルをロード中: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.to(device)
    model.eval()

    print(f"モデルのロードが完了しました。 device={device}")

    return tokenizer, model


def generate_one_sentence(
    prompt: str,
    tokenizer,
    model,
    device: str,
    max_new_tokens: int,
    top_k: int,
    top_p: float,
    temperature: float,
    min_generated_chars: int,
    max_retries: int,
) -> str:
    """
    prompt に続く文章を1つ生成する。

    戻り値は prompt を含めず、
    「生成されたsuffix部分だけ」にする。
    """

    best_text = ""
    best_length = -1

    for _attempt in range(max_retries + 1):
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
        ).to(device)

        input_length = inputs["input_ids"].shape[1]

        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        # prompt部分のtokenを除外
        generated_ids = output_ids[0][input_length:]

        generated_text = tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        )

        if len(generated_text) > best_length:
            best_text = generated_text
            best_length = len(generated_text)

        if len(generated_text) >= min_generated_chars:
            return generated_text

    return best_text


def generate_independent_sentences(
    prompt: str,
    tokenizer,
    model,
    device: str,
    pattern_count: int,
    max_new_tokens: int,
    top_k: int,
    top_p: float,
    temperature: float,
    min_generated_chars: int,
    max_retries_per_pattern: int,
) -> list[str]:
    patterns: list[str] = []

    for _ in range(pattern_count):
        generated = generate_one_sentence(
            prompt=prompt,
            tokenizer=tokenizer,
            model=model,
            device=device,
            max_new_tokens=max_new_tokens,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            min_generated_chars=min_generated_chars,
            max_retries=max_retries_per_pattern,
        )

        patterns.append(generated)

    return patterns


def save_sentences_to_csv(
    rows: list[tuple[str, str]],
    output_path: Path,
    include_prompt_column: bool,
) -> None:
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        writer = csv.writer(f)

        headers = ["text"]

        if include_prompt_column:
            headers = ["prompt"] + headers

        writer.writerow(headers)

        for prompt, text in rows:
            row = [text]

            if include_prompt_column:
                row = [prompt] + row

            writer.writerow(row)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "prompt",
        nargs="?",
        default=(
            "お客様に警戒警備のお願いです"
            "駅構内車内で不審なものを見かけましたら"
            "お近くの東京メトロ社員または"
        ),
    )

    parser.add_argument(
        "--model",
        default="rinna/japanese-gpt2-small",
        help="Hugging Face model name",
    )

    parser.add_argument(
        "--pattern-count",
        "--patterns-per-prefix",
        dest="pattern_count",
        type=int,
        default=2,
        help="各prefixごとに生成する文の件数",
    )

    parser.add_argument(
        "--prefix-count",
        type=int,
        default=0,
        help=(
            "未指定または0なら全文まで、"
            "先頭から1文字ずつ進めて処理。"
            "1以上なら指定件数ぶん処理"
        ),
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=80,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.95,
    )

    parser.add_argument(
        "--min-generated-chars",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--max-retries-per-pattern",
        type=int,
        default=10,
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
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
    )

    parser.add_argument(
        "--json",
        action="store_true",
    )

    return parser


def resolve_device(
    requested_device: str,
) -> str:
    if requested_device != "auto":
        return requested_device

    if torch.cuda.is_available():
        return "cuda"

    if (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        return "mps"

    return "cpu"


def main() -> None:
    args = build_arg_parser().parse_args()

    device = resolve_device(args.device)

    tokenizer, model = load_model(
        model_name=args.model,
        device=device,
    )

    prompts = build_target_prompts(
        args.prompt,
        args.prefix_count,
    )

    rows: list[tuple[str, str]] = []

    total_prompts = len(prompts)

    for prompt_index, prompt in enumerate(
        prompts,
        start=1,
    ):
        print(
            f"[{prompt_index}/{total_prompts}] "
            f"{len(prompt)}文字目を処理中: {prompt}"
        )

        patterns = generate_independent_sentences(
            prompt=prompt,
            tokenizer=tokenizer,
            model=model,
            device=device,
            pattern_count=args.pattern_count,
            max_new_tokens=args.max_new_tokens,
            top_k=args.top_k,
            top_p=args.top_p,
            temperature=args.temperature,
            min_generated_chars=args.min_generated_chars,
            max_retries_per_pattern=(
                args.max_retries_per_pattern
            ),
        )

        for pattern in patterns:
            rows.append(
                (
                    prompt,
                    pattern,
                )
            )

    save_sentences_to_csv(
        rows,
        args.output_csv,
        include_prompt_column=len(prompts) > 1,
    )

    if args.json:
        print(
            json.dumps(
                {
                    "model": args.model,
                    "device": device,
                    "output_csv": str(args.output_csv),
                    "prompt_count": len(prompts),
                    "pattern_count": len(rows),
                },
                ensure_ascii=False,
            )
        )
        return

    print(f"保存先: {args.output_csv}")
    print(f"入力数: {len(prompts)}")
    print(f"パターン数: {len(rows)}")


if __name__ == "__main__":
    main()