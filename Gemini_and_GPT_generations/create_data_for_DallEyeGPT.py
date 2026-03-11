import os

import pandas as pd


def get_prompt_row(row):
    system_message = {"role": "system", "content": row["system_message"]}
    user_message = {"role": "user", "content": row["text"]}
    assistant_message = {"role": "assistant", "content": row["true_question"]}
    return {"messages": [system_message, user_message, assistant_message]}


def convert_scanptah_syntax_data_to_gpt_train_format(
    prev_format_scanpath_syntax_data_path: str,
    output_path: str,
    with_sample: bool = False,
):
    # Convert previous format to new format and save as jsonl
    prev_format = pd.read_csv(prev_format_scanpath_syntax_data_path)
    new_format_rows = []
    for _, row in prev_format.iterrows():
        new_format_rows.append(get_prompt_row(row))
    new_format_df = pd.DataFrame(new_format_rows)
    new_format_df.to_json(output_path, orient="records", lines=True)
    if with_sample:
        new_format_df.sample(30, random_state=42).to_json(
            output_path.replace(".jsonl", "_sample.jsonl"), orient="records", lines=True
        )


if __name__ == "__main__":
    load_dir = "ln_shared_data/question-decoding-data/DalEyeGPT_Inputs/fixations_next_sac_fixations_none_paragraph_feat_word_index_word_duration_next_saccade_direction_textual_material_between/folds"
    save_dir = "ln_shared_data/question-decoding-data/DalEyeGPT_Inputs/fixations_next_sac_fixations_none_paragraph_feat_word_index_word_duration_next_saccade_direction_textual_material_between/gpt_input_format_folds"
    os.makedirs(save_dir, exist_ok=True)

    # Save configuration
    for fold in range(10):
        os.makedirs(f"{save_dir}/fold_{fold}", exist_ok=True)

        regime_names = [
            "train",
            "new_item",
            "new_subject",
            "new_item_and_subject",
            "all",
        ]

        convert_scanptah_syntax_data_to_gpt_train_format(
            f"{load_dir}/fold_{fold}/text_scanpaths_train_fold={fold}.csv",
            f"{save_dir}/fold_{fold}/text_scanpaths_train_fold={fold}.jsonl",
            with_sample=True,
        )

        for val_name in regime_names[1:]:
            convert_scanptah_syntax_data_to_gpt_train_format(
                f"{load_dir}/fold_{fold}/text_scanpaths_val_fold={fold}_regime={val_name}.csv",
                f"{save_dir}/fold_{fold}/text_scanpaths_val_fold={fold}_regime={val_name}.jsonl",
                with_sample=True,
            )
        for test_name in regime_names[1:]:
            convert_scanptah_syntax_data_to_gpt_train_format(
                f"{load_dir}/fold_{fold}/text_scanpaths_test_fold={fold}_regime={test_name}.csv",
                f"{save_dir}/fold_{fold}/text_scanpaths_test_fold={fold}_regime={test_name}.jsonl",
                with_sample=True,
            )
