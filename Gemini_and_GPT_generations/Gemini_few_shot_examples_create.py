import json
import os

import pandas as pd
from API_keys import GEMINI_API_KEY
from google import genai
from tqdm import tqdm
import os
import json
import numpy as np

MODEL_NAME = "gemini-3-pro-preview"


def split_unique_paragraph_id(df: pd.DataFrame) -> pd.DataFrame | None:
    """This function splits the unique_paragraph_id column into batch, article_id, level, and paragraph_id columns.
    Args:
        df (pd.DataFrame): The DataFrame to split the unique_paragraph_id column.
    Returns:
        _type_: _description_
    """
    split_columns = df["unique_paragraph_id"].str.split("_", expand=True)
    # Assign the resulting columns to the DataFrame
    return df.assign(
        unique_article_id=split_columns[0] + "_" + split_columns[1]
    )


def create_prompts_test_file(train_input_path: str, val_input_paths: list[str], test_input_path: str, output_path: str, num_samples_test: int, num_samples_train: int, same_participent: bool, same_item: bool, client, divide_to_parts: bool = False) -> bool:
    # Create prompts for all rows in the test file, return False if any fails. All train in context
    batch_model_name = (
        MODEL_NAME if MODEL_NAME.startswith("models/") else f"models/{MODEL_NAME}"
    )
    list_full_prompts = []
    val_dfs = [pd.read_csv(val_input_path) for val_input_path in val_input_paths]
    test_df = pd.read_csv(test_input_path)
    train_df = pd.read_csv(train_input_path)
    train_val_df = pd.concat([train_df] + val_dfs, ignore_index=True)
    system_message = train_df.iloc[0]["system_message"]

    test_df = split_unique_paragraph_id(test_df)
    train_val_df = split_unique_paragraph_id(train_val_df)

    # sample num_sampes_test examples from test_input_df to create prompts
    if num_samples_test is None:
        sampled_test_df = test_df
    else:
        sampled_test_df = test_df.sample(n=num_samples_test)
    for _, row_test in tqdm(sampled_test_df.iterrows(), total=len(sampled_test_df), desc="rows_in_test_df"):
        full_context = system_message
        participant_id = row_test["participant_id"]
        unique_paragraph_id = row_test["unique_paragraph_id"]
        unique_article_id = row_test["unique_article_id"]
            
        if num_samples_train is None:
            sampled_train_val_df = train_val_df
        else:
            # filter based on regime
            if same_participent:
                filtered_train_val_df = train_val_df[(train_val_df["participant_id"] == participant_id) & (train_val_df["unique_article_id"] != unique_article_id)]
            if same_item:
                filtered_train_val_df = train_val_df[(train_val_df["unique_paragraph_id"] == unique_paragraph_id) & (train_val_df["participant_id"] != participant_id)]
            if (not same_participent) and (not same_item):
                filtered_train_val_df = train_val_df[(train_val_df["participant_id"] != participant_id) & (train_val_df["unique_article_id"] != unique_article_id)]
            sampled_train_val_df = filtered_train_val_df.sample(n=num_samples_train)

        for _, row_train in tqdm(
            sampled_train_val_df.iterrows(),
            total=len(sampled_train_val_df),
            desc="rows_in_train_val_df",
            leave=False,
        ):
            input_example_text = row_train["text"]
            input_example_true_question = row_train["true_question"]
            full_context += f"\n\n<Example>\n\t<INPUT>\n\t\t{input_example_text}\n\t</INPUT>\n\n\t<OUTPUT>\n\t\t{input_example_true_question}\n\t</OUTPUT>\n</Example>"

        test_data_row_text = row_test["text"]
        full_prompt = f"{full_context}\n\n\t{test_data_row_text}"
        list_full_prompts.append(
            {
                "key": f"{participant_id}-{unique_paragraph_id}",
                "request": {
                    "model": batch_model_name,
                    "contents": [{"parts": [{"text": full_prompt}]}],
                },
            }
        )

    if divide_to_parts:
        chunk_size = 10
        base_path, extension = os.path.splitext(output_path)
        os.makedirs(os.path.dirname(base_path), exist_ok=True)
        for start_idx in range(0, len(list_full_prompts), chunk_size):
            chunk = list_full_prompts[start_idx : start_idx + chunk_size]
            part_idx = (start_idx // chunk_size) + 1
            part_path = f"{base_path}_part_{part_idx}{extension}"
            with open(part_path, "w") as f:
                for item in chunk:
                    f.write(f"{json.dumps(item)}\n")
    else:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w") as f:
            for item in list_full_prompts:
                f.write(f"{json.dumps(item)}\n")


def create_prompts_fold(
    parent_input_path: str,
    fold_num: int,
    parent_output_path: str,
    num_samples_test: int,
    num_samples_train: int,
    client,
    divide_to_parts: bool = False,
) -> bool:
    train_input_path = (
        f"{parent_input_path}/fold_{fold_num}/text_scanpaths_train_fold={fold_num}.csv"
    )
    val_input_paths = [
        f"{parent_input_path}/fold_{fold_num}/text_scanpaths_val_fold={fold_num}_regime={regime}.csv"
        for regime in ["new_item", "new_subject", "new_item_and_subject"]
    ]
    # Create prompts for all regimes in the fold, return False if any fails
    regimes = [
        ("new_item", True, False),
        ("new_subject", False, True),
        ("new_item_and_subject", False, False),
    ]
    for regime, same_participent, same_item in tqdm(
        regimes, total=len(regimes), desc="regimes"
    ):
        test_input_path = f"{parent_input_path}/fold_{fold_num}/text_scanpaths_test_fold={fold_num}_regime={regime}.csv"
        output_path = f"{parent_output_path}/fold_{fold_num}/input_test_fold={fold_num}_regime={regime}.json"

        create_prompts_test_file(
            train_input_path,
            val_input_paths,
            test_input_path,
            output_path,
            num_samples_test,
            num_samples_train,
            same_participent=same_participent,
            same_item=same_item,
            client=client,
            divide_to_parts=divide_to_parts,
        )


def calculate_prompt_tokens(jsonl_path: str, client) -> int:
    first_row = pd.read_json(jsonl_path, lines=True).iloc[0]
    prompt = first_row["request"]["contents"][0]["parts"][0]["text"]
    total_tokens = client.models.count_tokens(model=MODEL_NAME, contents=prompt)
    print("total_tokens: ", total_tokens)
    return total_tokens


def main():
    np.random.seed(42)
    current_configuration = "10_train_in_few-shot"  # options: "all_train_in_few-shot", "10_train_in_few-shot"
    INPUT_PARAMS = {
        "all_train_in_few-shot": {
            "num_samples_test": 1,
            "num_samples_train": None,
            "output_path": "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_batch_input/Gemini_few_shot_batch_input/all_train_in_few-shot",
            "divide_to_parts": False,
        },
        "10_train_in_few-shot": {
            "num_samples_test": None,
            "num_samples_train": 10,
            "output_path": "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_batch_input/Gemini_few_shot_batch_input/10_train_in_few-shot",
            "divide_to_parts": True,
        },
    }
    # create prompts files (for batch jobs) for all folds and regimes
    client = genai.Client(api_key=GEMINI_API_KEY)
    input_path = "ln_shared_data/question-decoding-data/DalEyeGPT_Inputs/fixations_next_sac_fixations_none_paragraph_feat_word_index_word_duration_next_saccade_direction_textual_material_between/folds"

    cfg = INPUT_PARAMS[current_configuration]
    divide_to_parts = cfg.get("divide_to_parts", False)
    (output_path, num_samples_train, num_samples_test) = (
        cfg["output_path"],
        cfg["num_samples_train"],
        cfg["num_samples_test"],
    )

    for fold_num in range(10):
        create_prompts_fold(input_path, fold_num, output_path, num_samples_test, num_samples_train, client, divide_to_parts=divide_to_parts)


if __name__ == "__main__":
    main()
