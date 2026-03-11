import csv
import os
import time

from API_keys import OPENAI_API_KEY
from openai import OpenAI


def upload_data_to_openai(file_path: str, openai_client) -> str:
    with open(file_path, "rb") as f:
        # keep only first 10 rows for testing
        response = openai_client.files.create(file=f, purpose="fine-tune")
    return response.id


def create_fine_tune_job(
    training_file_id: str, validation_file: str, openai_client, model: str
) -> str:
    response = openai_client.fine_tuning.jobs.create(
        training_file=training_file_id,
        validation_file=validation_file,
        model=model,
        method={
            "type": "supervised",
            "supervised": {
                "hyperparameters": {"n_epochs": 1},
            },
        },
    )
    return response.id


def fine_tune_fold(
    input_dir: str,
    fold_num: int,
    openai_client,
    model_name: str,
    ids_file_path: str,
    do_sample: bool = True,
):
    # Fine-tune model for a specific fold

    if do_sample:
        train_path = f"{input_dir}/fold_{fold_num}/text_scanpaths_train_fold={fold_num}_sample.jsonl"
        val_path = f"{input_dir}/fold_{fold_num}/text_scanpaths_val_fold={fold_num}_regime=all_sample.jsonl"
    else:
        train_path = (
            f"{input_dir}/fold_{fold_num}/text_scanpaths_train_fold={fold_num}.jsonl"
        )
        val_path = f"{input_dir}/fold_{fold_num}/text_scanpaths_val_fold={fold_num}_regime=all.jsonl"

    training_file_id = upload_data_to_openai(train_path, openai_client)
    validation_file_id = upload_data_to_openai(val_path, openai_client)
    print(
        f"training_file_id: {training_file_id}, validation_file_id: {validation_file_id}"
    )
    fine_tune_job_id = create_fine_tune_job(
        training_file_id, validation_file_id, openai_client, model_name
    )
    print(f"Fine-tune job created with ID: {fine_tune_job_id}")

    updated_at_time = time.time()

    # Write to CSV file
    file_exists = os.path.isfile(ids_file_path)
    with open(ids_file_path, "a", newline="") as csvfile:
        fieldnames = [
            "fold_num",
            "training_file_id",
            "validation_file_id",
            "fine_tune_job_id",
            "updated_at_time",
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerow(
            {
                "fold_num": fold_num,
                "training_file_id": training_file_id,
                "validation_file_id": validation_file_id,
                "fine_tune_job_id": fine_tune_job_id,
                "updated_at_time": updated_at_time,
            }
        )


if __name__ == "__main__":
    DOES_HAVE_EYE_MOVEMENTS = False
    MODEL_NAME = "gpt-4o-mini-2024-07-18"
    openai_client = OpenAI(api_key=OPENAI_API_KEY)

    if DOES_HAVE_EYE_MOVEMENTS:
        input_dir = "ln_shared_data/question-decoding-data/DalEyeGPT_Inputs/fixations_next_sac_fixations_none_paragraph_feat_word_index_word_duration_next_saccade_direction_textual_material_between/gpt_input_format_folds"
    else:
        input_dir = "ln_shared_data/question-decoding-data/DalEyeGPT_only_text_input"

    if DOES_HAVE_EYE_MOVEMENTS:
        ids_file_path = "notebooks/question-decoding/outputs/fine_tune_ids_DallEyeGPT.csv"
    else:
        ids_file_path = "notebooks/question-decoding/outputs/fine_tune_ids_DallEyeGPT_only_text.csv"

    for fold_num in range(10):
        fine_tune_fold(
            input_dir=input_dir,
            fold_num=fold_num,
            openai_client=openai_client,
            do_sample=False,
            ids_file_path=ids_file_path,
            model_name=MODEL_NAME,
        )
