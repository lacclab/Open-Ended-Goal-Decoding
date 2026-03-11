#!/usr/bin/env python3
"""
Script to concatenate GPT (DalEyeGPT) prediction files from all fold subdirectories
and save the result as trial_level_test_results.csv.

Usage:
    python concat_gpt_predictions.py [--input_dir INPUT_DIR] [--output_dir OUTPUT_DIR] [--num_folds NUM_FOLDS]
"""

import argparse
from pathlib import Path

import pandas as pd

DEFAULT_INPUT_DIR = "ln_shared_data/question-decoding-data/DalEyeGPT_only_text_output/merged_results_with_metadata"
DEFAULT_OUTPUT_DIR = "ln_shared_data/question-decoding-results/GPT_only_text"

COLUMN_MAPPING = {
    "participant_id": "subjects",
    "unique_paragraph_id": "items",
    "generated_question": "generated_text",
    "fold": "fold_index",
}


def concat_gpt_predictions(
    input_dir: str = DEFAULT_INPUT_DIR, num_folds: int = 10
) -> pd.DataFrame:
    """Concatenate GPT prediction files from all folds."""
    input_path = Path(input_dir)

    all_dataframes = []
    for fold_idx in range(num_folds):
        file_path = (
            input_path
            / f"fold_{fold_idx}"
            / f"results_test_fold={fold_idx}_regime=all.csv"
        )
        df = pd.read_csv(file_path)
        print(f"Read {file_path}: {df.shape[0]} rows")
        all_dataframes.append(df)

    combined_df = pd.concat(all_dataframes, ignore_index=True)
    combined_df = combined_df.rename(columns=COLUMN_MAPPING)
    print(f"Total rows after concatenation: {combined_df.shape[0]}")
    return combined_df


def main():
    parser = argparse.ArgumentParser(
        description="Concatenate GPT prediction files from all folds."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default=DEFAULT_INPUT_DIR,
        help="Base directory containing the GPT outputs",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for results",
    )
    parser.add_argument(
        "--num_folds", type=int, default=10, help="Number of folds to process"
    )
    args = parser.parse_args()

    combined_df = concat_gpt_predictions(
        input_dir=args.input_dir, num_folds=args.num_folds
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "trial_level_test_results.csv"
    combined_df.to_csv(output_path, index=False)
    print(f"Output saved to: {output_path}")


if __name__ == "__main__":
    main()
