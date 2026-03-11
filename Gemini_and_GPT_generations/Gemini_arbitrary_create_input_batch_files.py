from google import genai
import pandas as pd
from tqdm import tqdm
import os
import json

MODEL_NAME = "gemini-3-pro-preview"

# taken from notebooks/question-decoding/LLM_on_scanpath_syntax.py
SYSTEM_MESSAGE_FOR_PARAGRAPH_ONLY_INPUT = """Task Description:
Your task is to generate a question a reader had in mind before reading a given paragraph. The input data is the paragraph itself in a standard textual format.

Input Format:
You will receive a paragraph in plain text format:

[Paragraph text]

Expected Output:
Generate the exact original question provided to the reader, accurately inferred from the paragraph content. Identify key themes, concepts, or statements in the paragraph that strongly indicate the question that initially motivated the reading.

Instructions:

Your output must precisely match the original question presented to the reader.

Focus specifically on central concepts, themes, or statements within the paragraph.

Produce only the exact original question as your output."""


def create_prompts_test_file(input_path: str, input_path_paragraphs: str, output_path: str) -> bool:
    # Create prompts for all rows in the test file, return False if any fails
    batch_model_name = MODEL_NAME if MODEL_NAME.startswith("models/") else f"models/{MODEL_NAME}"
    list_full_prompts = []
    df_paragraphs = pd.read_csv(input_path_paragraphs)
    for index, row in tqdm(pd.read_csv(input_path).iterrows(), total=len(pd.read_csv(input_path)), desc="rows_in_df"):
        participant_id = row["participant_id"]
        unique_paragraph_id = row["unique_paragraph_id"]
        trial_data = df_paragraphs[(df_paragraphs["items"] == unique_paragraph_id) & (df_paragraphs["subjects"] == participant_id)]["paragraph"]
        assert not trial_data.empty, f"Expected at least one matching paragraph for participant_id {participant_id} and unique_paragraph_id {unique_paragraph_id}, but found none."
        assert trial_data.nunique() == 1, (
            f"Expected all matching paragraphs to be identical for participant_id {participant_id} and "
            f"unique_paragraph_id {unique_paragraph_id}, but found {trial_data.nunique()} unique values."
        )
        trial_data = trial_data.values[0]
        system_message = SYSTEM_MESSAGE_FOR_PARAGRAPH_ONLY_INPUT
        full_prompt = f"{system_message}\n\nInput data:\n{trial_data}\n\nQuestion:"
        list_full_prompts.append({
            "key": f"{participant_id}-{unique_paragraph_id}",
            "request": {"model": batch_model_name,
                        "contents": [{"parts": [{"text": full_prompt}]}],}})
    
    # save prompts to output_path as jsonl
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        for item in list_full_prompts:
            f.write(f"{json.dumps(item)}\n")
    return True


def create_prompts_fold(input_path_paragraphs: str, input_path_with_folds: str, fold_num: int, output_path: str) -> bool:
    # Create prompts for all regimes in the fold, return False if any fails
    for regime in tqdm(["new_item", "new_subject", "new_item_and_subject"], desc="regimes"):
        fold_input_path = f"{input_path_with_folds}/fold_{fold_num}/text_scanpaths_test_fold={fold_num}_regime={regime}.csv"
        fold_output_path = f"{output_path}/fold_{fold_num}/input_test_fold={fold_num}_regime={regime}.json"
        if not create_prompts_test_file(fold_input_path, input_path_paragraphs, fold_output_path):
            print(f"Error creating prompts for fold {fold_num}, regime {regime}")
            return False
    return True


def main():
    # create prompts files (for batch jobs) for all folds and regimes
    input_path_paragraphs = "ln_shared_data/question-decoding-results/gpt_generated_questions/gpt_generated_questions.csv"
    input_path_with_folds = "ln_shared_data/question-decoding-data/DalEyeGPT_Inputs/fixations_next_sac_fixations_none_paragraph_feat_word_index_word_duration_next_saccade_direction_textual_material_between/folds"
    output_path = "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_batch_input/Gemini_arbitrary_batch_input"
    
    for fold_num in tqdm(range(10), desc="Folds"):
        create_prompts_fold(input_path_paragraphs, input_path_with_folds, fold_num, output_path)


if __name__ == "__main__":
    main()