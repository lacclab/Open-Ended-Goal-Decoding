import json
import os

import pandas as pd
from API_keys import GEMINI_API_KEY
from google import genai
from tqdm import tqdm

MODEL_NAME = "gemini-3-pro-preview"


def create_prompts_test_file(input_path: str, output_path: str, client) -> bool:
    # Create prompts for all rows in the test file, return False if any fails
    batch_model_name = (
        MODEL_NAME if MODEL_NAME.startswith("models/") else f"models/{MODEL_NAME}"
    )
    list_full_prompts = []
    for index, row in tqdm(
        pd.read_csv(input_path).iterrows(),
        total=len(pd.read_csv(input_path)),
        desc="rows_in_df",
    ):
        participant_id = row["participant_id"]
        unique_paragraph_id = row["unique_paragraph_id"]
        system_message = row["system_message"]
        trial_data = row["text"]
        full_prompt = f"{system_message}\n{trial_data}"
        list_full_prompts.append(
            {
                "key": f"{participant_id}-{unique_paragraph_id}",
                "request": {
                    "model": batch_model_name,
                    "contents": [{"parts": [{"text": full_prompt}]}],
                },
            }
        )

    # save prompts to output_path as jsonl
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        for item in list_full_prompts:
            f.write(f"{json.dumps(item)}\n")
    return True


def create_prompts_fold(
    input_path: str, fold_num: int, output_path: str, client
) -> bool:
    # Create prompts for all regimes in the fold, return False if any fails
    for regime in tqdm(
        ["new_item", "new_subject", "new_item_and_subject"], desc="regimes"
    ):
        fold_input_path = f"{input_path}/fold_{fold_num}/text_scanpaths_test_fold={fold_num}_regime={regime}.csv"
        fold_output_path = f"{output_path}/fold_{fold_num}/input_test_fold={fold_num}_regime={regime}.json"
        if not create_prompts_test_file(fold_input_path, fold_output_path, client):
            print(f"Error creating prompts for fold {fold_num}, regime {regime}")
            return False
    return True


def main():
    # create prompts files (for batch jobs) for all folds and regimes
    client = genai.Client(api_key=GEMINI_API_KEY)
    input_path = "ln_shared_data/question-decoding-data/DalEyeGPT_Inputs/fixations_next_sac_fixations_none_paragraph_feat_word_index_word_duration_next_saccade_direction_textual_material_between/folds"
    output_path = "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_batch_input/Gemini_zero_shot_batch_input"

    for fold_num in tqdm(range(10), desc="Folds"):
        create_prompts_fold(input_path, fold_num, output_path, client)


if __name__ == "__main__":
    main()
