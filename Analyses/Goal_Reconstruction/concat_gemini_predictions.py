#!/usr/bin/env python3
"""
Script to concatenate Gemini zero-shot (or few-shot) prediction files from all fold subdirectories
across different evaluation regimes and save the result as trial_level_test_results.csv.

Usage:
    python concat_gemini_predictions.py <model_name> [--input_dir INPUT_DIR] [--shot_type SHOT_TYPE]

Example:
    python concat_gemini_predictions.py Gemini_zero_shot
    python concat_gemini_predictions.py Gemini_few_shot --shot_type few_shot
"""

import argparse
from pathlib import Path

import pandas as pd


def concat_gemini_predictions(
    model_name: str,
    input_dir: str = "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_output",
    shot_type: str = "zero_shot",
    num_folds: int = 10,
) -> pd.DataFrame:
    """
    Concatenate Gemini prediction files from all folds and regimes.

    Args:
        model_name: Name of the model (used for output path)
        input_dir: Base directory containing the Gemini outputs
        shot_type: Either "zero_shot" or "few_shot"
        num_folds: Number of folds to process (default: 10)

    Returns:
        pd.DataFrame: Concatenated dataframe
    """
    if shot_type == "few_shot":
        input_path = Path(input_dir) / shot_type / "10_train_in_few-shot"
    else:
        # zero_shot and arbitrary use the same structure
        input_path = Path(input_dir) / shot_type

    # Define the evaluation regimes to concatenate
    regimes = ["new_item_and_subject", "new_item", "new_subject"]

    all_dataframes = []

    for fold_idx in range(num_folds):
        fold_dir = input_path / f"fold_{fold_idx}"

        for regime in regimes:
            if shot_type == "few_shot":
                file_name = (
                    f"results_test_fold={fold_idx}_regime={regime}_all_parts_merged.csv"
                )
            else:
                file_name = f"results_test_fold={fold_idx}_regime={regime}_merged.csv"
            file_path = fold_dir / file_name

            if not file_path.exists():
                print(f"Warning: File not found: {file_path}")
                continue

            try:
                df = pd.read_csv(file_path)
                print(f"Read {file_path}: {df.shape[0]} rows")
                all_dataframes.append(df)
            except Exception as e:
                print(f"Error reading {file_path}: {e}")
                continue

    if not all_dataframes:
        raise ValueError("No valid prediction files could be read.")

    # Concatenate all dataframes
    combined_df = pd.concat(all_dataframes, ignore_index=True)
    print(f"\nTotal rows after concatenation: {combined_df.shape[0]}")

    # Rename columns to match expected format
    # Input columns: participant_id, unique_paragraph_id, generated_question, fold, eval_regime, eval_type
    # Expected columns: subjects, items, generated_text, fold_index, eval_regime, eval_type
    column_mapping = {
        "participant_id": "subjects",
        "unique_paragraph_id": "items",
        "generated_question": "generated_text",
        "fold": "fold_index",
    }

    combined_df = combined_df.rename(columns=column_mapping)

    # Verify required columns exist
    required_columns = [
        "generated_text",
        "subjects",
        "items",
        "eval_regime",
        "eval_type",
        "fold_index",
    ]
    missing_columns = [
        col for col in required_columns if col not in combined_df.columns
    ]
    if missing_columns:
        print(f"Warning: Missing columns: {missing_columns}")
        print(f"Available columns: {combined_df.columns.tolist()}")

    return combined_df


def main():
    parser = argparse.ArgumentParser(
        description="Concatenate Gemini prediction files from all folds and regimes."
    )
    parser.add_argument(
        "model_name",
        type=str,
        help="Name of the model (used for output directory name)",
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default="ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_output",
        help="Base directory containing the Gemini outputs",
    )
    parser.add_argument(
        "--shot_type",
        type=str,
        default="zero_shot",
        choices=["zero_shot", "few_shot", "arbitrary"],
        help="Shot type: zero_shot, few_shot, or arbitrary",
    )
    parser.add_argument(
        "--num_folds",
        type=int,
        default=10,
        help="Number of folds to process",
    )

    args = parser.parse_args()

    # Concatenate predictions
    combined_df = concat_gemini_predictions(
        model_name=args.model_name,
        input_dir=args.input_dir,
        shot_type=args.shot_type,
        num_folds=args.num_folds,
    )

    # Create output directory and save
    output_dir = Path(
        f"ln_shared_data/question-decoding-results/+data=Hunting,+data_path=onestop_v1,"
        f"+model={args.model_name},+trainer=Unsloth,trainer.wandb_job_type=hyperparameter_sweep_{args.model_name}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "trial_level_test_results.csv"
    combined_df.to_csv(output_path, index=False)

    print(f"\nOutput saved to: {output_path}")
    print(f"Final shape: {combined_df.shape}")
    print(f"Columns: {combined_df.columns.tolist()}")


if __name__ == "__main__":
    main()
