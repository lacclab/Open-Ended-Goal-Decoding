#!/usr/bin/env python3
"""
Script to concatenate predictions_fold-<FOLD_IDX>.csv files from all fold subdirectories
and save the result as trial_level_test_results.csv.

Usage:
    python concat_predictions.py <directory_path>

Example:
    python concat_predictions.py ln_shared_data/question-decoding-data/DalEyeLlama_Scanpaths_Input_final/fixations_next_sac_fixations_none_paragraph_feat_word_index_word_duration_next_saccade_direction_textual_material_between
"""

import glob
import os
from pathlib import Path

import pandas as pd


def find_prediction_files(directory):
    """
    Find all predictions_fold-<FOLD_IDX>.csv files in the given directory.

    Args:
        directory (str): Path to the directory containing fold subdirectories

    Returns:
        list: List of paths to prediction files, sorted by fold index
    """
    directory = Path(directory)

    # Pattern to match fold directories and prediction files
    pattern = directory / "fold_*" / "predictions_fold-*.csv"

    # Find all matching files
    prediction_files = glob.glob(str(pattern))

    # Sort files by fold index
    def extract_fold_number(filepath):
        """Extract fold number from filepath for sorting"""
        filename = os.path.basename(filepath)
        # Extract number from predictions_fold-X.csv
        fold_num = filename.split("predictions_fold-")[1].split(".csv")[0]
        return int(fold_num)

    prediction_files.sort(key=extract_fold_number)

    return prediction_files


def find_prediction_files2(directory):
    """
    Find all predictions_fold-<FOLD_IDX>.csv files in the given directory.

    Args:
        directory (str): Path to the directory containing fold subdirectories

    Returns:
        list: List of paths to prediction files, sorted by fold index
    """
    directory = Path(directory)

    # Pattern to match fold directories and prediction files
    pattern = directory / "fold_*" / "results_test_fold=*_regime=all.csv"

    # Find all matching files
    prediction_files = glob.glob(str(pattern))

    # Sort files by fold index
    def extract_fold_number(filepath):
        """Extract fold number from filepath for sorting"""
        filename = os.path.basename(filepath)
        # Extract number from results_test_fold=X_regime=all.csv
        fold_num = filename.split("results_test_fold=")[1].split("_regime=all.csv")[0]
        return int(fold_num)

    prediction_files.sort(key=extract_fold_number)

    return prediction_files


def find_prediction_files3(directory):
    """
    Find all predictions_fold-<FOLD_IDX>.csv files in the given directory.

    Args:
        directory (str): Path to the directory containing fold subdirectories

    Returns:
        list: List of paths to prediction files, sorted by fold index
    """
    directory = Path(directory)

    # Pattern to match fold directories and prediction files
    pattern = directory / "fold_*" / "text_scanpaths_test_fold=*_regime=all.csv"

    # Find all matching files
    prediction_files = glob.glob(str(pattern))

    # Sort files by fold index
    def extract_fold_number(filepath):
        """Extract fold number from filepath for sorting"""
        filename = os.path.basename(filepath)
        # Extract number from results_test_fold=X_regime=all.csv
        fold_num = filename.split("text_scanpaths_test_fold=")[1].split(
            "_regime=all.csv"
        )[0]
        return int(fold_num)

    prediction_files.sort(key=extract_fold_number)

    return prediction_files


def concat_predictions(directory, output_filename="trial_level_test_results.csv"):
    """
    Concatenate all prediction files and save to output file.

    Args:
        directory (str): Path to the directory containing prediction files
        output_filename (str): Name of the output file
    """
    directory = Path(directory)

    # Find all prediction files
    prediction_files = find_prediction_files3(directory)

    print(f"Found {len(prediction_files)} prediction files:")

    # Read and concatenate all files
    dataframes = []

    for file_path in prediction_files:
        # print(f"Reading {file_path}...")
        try:
            df = pd.read_csv(file_path)
            # print(f"  - Shape: {df.shape}")
            dataframes.append(df)
        except Exception as e:
            print(f"  - Error reading {file_path}: {e}")
            continue

    if not dataframes:
        print("No valid prediction files could be read.")
        return

    # Concatenate all dataframes
    # print("Concatenating dataframes...")
    combined_df = pd.concat(dataframes, ignore_index=True)

    # Save to output file
    combined_df.to_csv(output_filename, index=False)

    # print(f"Successfully concatenated {len(dataframes)} files")
    print(f"Final shape: {combined_df.shape}")
    print(f"Output saved to: {output_filename}")


def main():
    input_data_base_folder = "ln_shared_data/question-decoding-data/DalEyeGPT_Inputs/fixations_next_sac_fixations_none_paragraph_feat_word_index_word_duration_next_saccade_direction_textual_material_between/folds/"
    input_data_path = input_data_base_folder + "concatenated_test_regime=all.csv"
    input_data = pd.read_csv(input_data_path)
    input_data = input_data.rename(
        columns={
            "participant_id": "subjects",
            "unique_paragraph_id": "items",
            "fold": "fold_index",
        }
    )
    res_path = "ln_shared_data/question-decoding-results/+data=Hunting,+data_path=onestop_v1,+model=4o,+trainer=Unsloth,trainer.wandb_job_type=hyperparameter_sweep_4o/trial_level_test_results.csv"
    results = pd.read_csv(res_path)
    results = results.rename(columns={"output": "generated_text"})
    # concat_predictions(input_data_base_folder, input_data)
    rows_in_results = results.shape[0]
    rows_in_input = input_data.shape[0]
    assert rows_in_results == rows_in_input, (
        f"Number of rows in results ({rows_in_results}) does not match number of rows in input data ({rows_in_input})"
    )
    results = pd.concat([results, input_data], axis=1)
    assert results.shape[0] == rows_in_input, (
        "Number of rows changed after concatenation"
    )
    results.to_csv(res_path, index=False)

    """Main function to handle command line arguments or batch processing"""
    # PATHS = {
    #     # "F1": "ln_shared_data/question-decoding-data/DalEyeLlama_Scanpaths_Input_final/fixations_next_sac_fixations_none_paragraph_feat_word_index_word_duration_next_saccade_direction_textual_material_between",
    #     # "W1": "ln_shared_data/question-decoding-data/DalEyeLlama_Scanpaths_Input_final/words_saccades_words_none_paragraph_feat_word_index_word_total_dwell_time_incoming_forward_saccades_incoming_backward_saccades_outgoing_forward_saccades_outgoing_backward_saccades",
    #     # "B1": "ln_shared_data/question-decoding-data/DalEyeLlama_Scanpaths_Input_final/merged_fixations_next_sac_words_saccades",
    #     # "F2": "ln_shared_data/question-decoding-data/DalEyeLlama_Scanpaths_Input_final2/fixations_next_sac_fixations_none_paragraph_feat_word_index_word_duration_next_saccade_direction_textual_material_between",
    #     # "W2": "ln_shared_data/question-decoding-data/DalEyeLlama_Scanpaths_Input_final2/words_saccades_words_none_paragraph_feat_word_index_word_total_dwell_time_incoming_forward_saccades_incoming_backward_saccades_outgoing_forward_saccades_outgoing_backward_saccades",
    #     # "B2": "ln_shared_data/question-decoding-data/DalEyeLlama_Scanpaths_Input_final2/merged_fixations_next_sac_words_saccades",
    #     "4o": "ln_shared_data/question-decoding-data/DalEyeGPT_Outputs/fixations_next_sac_fixations_none_paragraph_feat_word_index_word_duration_next_saccade_direction_textual_material_between/fine_tune_results"
    # }
    # # TODOS
    # #1. output -> generated_text
    # OUTPUT_TEMPLATE = "ln_shared_data/question-decoding-results/+data=Hunting,+data_path=onestop_v1,+model={key},+trainer=Unsloth,trainer.wandb_job_type=hyperparameter_sweep_{key}"

    # if len(sys.argv) == 2:
    #     # Single directory mode
    #     dir_arg = sys.argv[1]
    #     key = None
    #     for k, v in PATHS.items():
    #         if os.path.abspath(v) == os.path.abspath(dir_arg):
    #             key = k
    #             break
    #     if key is None:
    #         print(f"Directory '{dir_arg}' not found in PATHS.")
    #         sys.exit(1)
    #     directories = [(key, dir_arg)]
    # elif len(sys.argv) == 1:
    #     # Batch mode: process all predefined paths
    #     print(
    #         "No directory argument provided. Running batch mode for predefined paths."
    #     )
    #     directories = list(PATHS.items())
    # else:
    #     print("Usage: python concat_predictions.py <directory_path>")
    #     print("Or run with no arguments to process all predefined paths.")
    #     sys.exit(1)

    # for key, directory in directories:
    #     print(f"\nProcessing directory: {directory}")
    #     if not os.path.exists(directory):
    #         print(f"Error: Directory '{directory}' does not exist.")
    #         continue
    #     if not os.path.isdir(directory):
    #         print(f"Error: '{directory}' is not a directory.")
    #         continue

    #     output_dir = OUTPUT_TEMPLATE.format(key=key)
    #     os.makedirs(output_dir, exist_ok=True)
    #     output_filename = os.path.join(output_dir, "trial_level_test_results.csv")
    #     concat_predictions(directory, output_filename=output_filename)


if __name__ == "__main__":
    main()
