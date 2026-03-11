import os
import shutil

import pandas as pd

INPUT_PARENT_FOLDER = "question-decoding/simple_scanpath/organized_results_3_version"
OUTPUT_PARENT_FOLDER = (
    "question-decoding/simple_scanpath/organized_results_3_version/clean_generated_text"
)
PROMPT_FOLDER = "FixDurImportancePassage"
INPUT_FOLDER = f"{INPUT_PARENT_FOLDER}/{PROMPT_FOLDER}"
OUTPUT_FOLDER = f"{OUTPUT_PARENT_FOLDER}/{PROMPT_FOLDER}"
ADDITION_TO_GENERATED_TEXT_PATH = "fold_0/predictions_fold-0.csv"
CSV_TO_CLEAN_PATH = f"{INPUT_FOLDER}/{ADDITION_TO_GENERATED_TEXT_PATH}"


def clean_generated_text(file_path):
    df = pd.read_csv(file_path)
    if "generated_text" not in df.columns:
        raise ValueError("The DataFrame does not contain a 'generated_text' column.")

    # if "generated text" starts with and ends with double apostrophes, remove them
    def strip_outer_quotes(s):
        s = str(s)
        if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
            return s[1:-1]
        return s

    df["generated_text"] = df["generated_text"].apply(strip_outer_quotes)

    # if generated text starts with "The reader is attempting to answer the following question: ", remove it
    prefix = "The reader is attempting to answer the following question: "
    df["generated_text"] = df["generated_text"].apply(
        lambda x: x[len(prefix) :] if x.startswith(prefix) else x
    )

    return df


def copy_input_folder_to_output_folder(input_path, output_path, csv_to_clean_path):
    def ignore_csv_to_clean(dir, files):
        # Ignore only the file to clean, not its parent directories
        ignore_file = os.path.basename(csv_to_clean_path)
        return [ignore_file] if ignore_file in files else []

    # Recursively copy everything except the CSV to clean
    shutil.copytree(
        input_path, output_path, ignore=ignore_csv_to_clean, dirs_exist_ok=True
    )

    # Clean and save the CSV to output_path
    input_csv_path = os.path.join(input_path, csv_to_clean_path)
    output_csv_path = os.path.join(output_path, csv_to_clean_path)
    cleaned_df = clean_generated_text(input_csv_path)
    cleaned_df.to_csv(output_csv_path, index=False)


if __name__ == "__main__":
    input_path = INPUT_FOLDER
    output_path = OUTPUT_FOLDER
    addition_csv_to_clean_path = ADDITION_TO_GENERATED_TEXT_PATH

    # Ensure the output directory not exists
    if os.path.exists(output_path):
        raise FileExistsError(
            f"The output directory {output_path} already exists. Please remove it before running the script."
        )

    # Copy files from input to output, excluding the csv_to_clean_path
    copy_input_folder_to_output_folder(
        input_path, output_path, addition_csv_to_clean_path
    )
