"""Download Qwen3 and prepare GSM8K for VERL's built-in local scorer."""

import argparse
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import snapshot_download
from verl.utils.reward_score.gsm8k import extract_solution


def format_example(row, index):
    answer = extract_solution(row["answer"])
    if answer is None:
        raise ValueError(f"Missing GSM8K answer at row {index}")

    prompt = (
        f"{row['question']}\nShow your work briefly. End with a separate line containing "
        "#### followed by a space and the numeric answer, with no units or punctuation."
    )
    return {
        "prompt": [{"role": "user", "content": prompt}],
        "data_source": "openai/gsm8k",
        "reward_model": {"style": "rule", "ground_truth": answer},
        "extra_info": {"index": index},
    }


def prepare(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset("openai/gsm8k", "main", revision="740312add88f781978c0658806c59bc2815b9866")
    for split, filename in (("train", "train.parquet"), ("test", "val.parquet")):
        rows = dataset[split]
        formatted = rows.map(format_example, with_indices=True, remove_columns=rows.column_names)
        formatted.to_parquet(directory / filename)

    snapshot_download(
        "Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca", local_dir=directory / "model"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    prepare(parser.parse_args().directory)
