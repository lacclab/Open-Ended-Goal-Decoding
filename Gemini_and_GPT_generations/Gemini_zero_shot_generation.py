import os

import pandas as pd
from API_keys import GEMINI_API_KEY
from google import genai
from google.genai import types
from tqdm import tqdm

MODEL_NAME = "gemini-3-pro-preview"


def generate_answer(context_and_question: str, client) -> str:
    # Generates an answer from Gemini given the context and question.
    try:
        response = client.models.generate_content(
            model="gemini-3-pro-preview",
            contents=context_and_question,
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_level="high")
            ),
        )

        return response.text, "success"
    except Exception as e:
        return f"Error generating answer: {str(e)}", "error"


def generate_answers_to_test_file(
    input_path: str, output_path: str, client
) -> list[str]:
    # Generate answers for all rows in the test file, saving intermediate results every 10 rows.
    output_path = output_path[:-4] + "_intermediate.csv"
    df_input = pd.read_csv(input_path)
    answers = []
    # add classification_label,participant_id,unique_paragraph_id,lonely_question,couple_question_1,couple_question_2,fold,eval_regime,eval_type
    for index, row in tqdm(df_input.iterrows(), total=len(df_input), desc="rows_in_df"):
        context = row["system_message"]
        question = row["text"]
        true_question = row["true_question"]
        context_and_question = f"{context}\n{question}"
        answer, error_or_success = generate_answer(context_and_question, client)
        # add classification_label,participant_id,unique_paragraph_id,lonely_question,couple_question_1,couple_question_2,fold,eval_regime,eval_type
        dict_to_add = {"output": answer}
        for column_name in [
            "true_question",
            "classification_label",
            "participant_id",
            "unique_paragraph_id",
            "lonely_question",
            "couple_question_1",
            "couple_question_2",
            "fold",
            "eval_regime",
            "eval_type",
        ]:
            dict_to_add[column_name] = row[column_name]
        dict_to_add["input_context"] = context_and_question
        dict_to_add["error_or_success"] = error_or_success
        answers.append(dict_to_add)
        if index % 10 == 0:
            # save intermediate results
            df_answers = pd.DataFrame(answers)
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            df_answers.to_csv(output_path)
    return answers


def generate_answers_fold(
    input_path: str, fold_num: int, output_path: str, client
) -> list[str]:
    # Generate answers for all regimes in the fold, and save their output files.
    for regime in tqdm(
        ["new_item", "new_subject", "new_item_and_subject"], desc="regimes"
    ):
        fold_input_path = f"{input_path}/fold_{fold_num}/text_scanpaths_test_fold={fold_num}_regime={regime}.csv"
        fold_output_path = f"{output_path}/fold_{fold_num}/results_test_fold={fold_num}_regime={regime}.csv"
        answers_file = generate_answers_to_test_file(
            fold_input_path, fold_output_path, client
        )
        df_answers = pd.DataFrame(answers_file)
        # save and create folder if not exists
        os.makedirs(os.path.dirname(fold_output_path), exist_ok=True)
        df_answers.to_csv(fold_output_path)


def main():
    # generate answers for all folds and regimes, and save output files
    client = genai.Client(api_key=GEMINI_API_KEY)
    input_path = "ln_shared_data/question-decoding-data/DalEyeGPT_Inputs/fixations_next_sac_fixations_none_paragraph_feat_word_index_word_duration_next_saccade_direction_textual_material_between/folds"
    output_path = "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_output/Gemini_zero_shot_output"

    for fold_num in tqdm(range(10), desc="Folds"):
        generate_answers_fold(input_path, fold_num, output_path, client)


if __name__ == "__main__":
    main()
