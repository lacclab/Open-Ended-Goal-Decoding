from google import genai
from google.genai import types
from API_keys import GEMINI_API_KEY
import pandas as pd
from tqdm import tqdm
import os
from google.genai.errors import ClientError
import time
import argparse


MODEL_NAME = "gemini-3-pro-preview"

def upload_file_to_gemini(file_path: str, client) -> str:
    # Uploads a file to Gemini (for later calling it in batch job) and returns the uploaded file name.
    file_name = os.path.basename(file_path)
    try:
        uploaded_file = client.files.upload(
            file=file_path,
            config=types.UploadFileConfig(display_name=file_name, mime_type='jsonl')
        )
        print(f"Uploaded file: {uploaded_file.name}")        
        return uploaded_file.name
    except Exception as e:
        raise Exception(f"Error uploading the file: {file_name}, error: {str(e)}")
    

def create_batch_job(uploaded_file_name: str, client) -> str:
    # Creates a batch job in Gemini using the uploaded file and returns the batch job name.
    pure_uploaded_file_name = uploaded_file_name.split(".jsonl")[0]
    batch_model_name = MODEL_NAME if MODEL_NAME.startswith("models/") else f"models/{MODEL_NAME}"
    while True:
        try:
            file_batch_job = client.batches.create(
            model=batch_model_name,
            src=uploaded_file_name,
            config={
                'display_name': pure_uploaded_file_name + "_batch_job",
            },
            )

            print(f"Created batch job: {file_batch_job.name}")
            return file_batch_job.name
        except ClientError as e:
            if e.code == 429:
                print(f"Rate limit exceeded when creating batch job for file: {pure_uploaded_file_name}. Retrying in 400 seconds...")
                time.sleep(400)
            else:
                raise Exception(f"Error creating batch job of file: {pure_uploaded_file_name}, error: {str(e)}")


def create_prompts_fold(fold_num: int, gemini_input_path: str, client, config_path, divided_into_parts: bool = False):
    # Create batch jobs for all regimes in the fold, and save their info to config file.
    for regime in tqdm(["new_item", "new_subject", "new_item_and_subject"], desc="regimes"):
        if divided_into_parts:
            part_num = 1
            while True:
                if os.path.exists(config_path):
                    df_config = pd.read_csv(config_path)
                    if ((df_config["fold_num"] == fold_num) & (df_config["regime"] == regime) & (df_config["part_num"] == part_num)).any():
                        print(f"Batch job for fold {fold_num}, regime {regime}, part {part_num} already exists in config. Skipping...")
                        part_num += 1
                        continue
                fold_gemini_input_path = f"{gemini_input_path}/fold_{fold_num}/input_test_fold={fold_num}_regime={regime}_part_{part_num}.json"
                if not os.path.exists(fold_gemini_input_path):
                    break
                print(f"Processing fold {fold_num}, regime {regime}, part {part_num}, file: {fold_gemini_input_path}")
                uploaded_file_name = upload_file_to_gemini(fold_gemini_input_path, client)
                print(f"Uploaded file name: {uploaded_file_name}")
                batch_job_name = create_batch_job(uploaded_file_name, client)
                print(f"Created batch job for fold {fold_num}, regime {regime}, part {part_num}")
                # add to config file (csv) if exists, otherwise create new
                if os.path.exists(config_path):
                    df_config = pd.read_csv(config_path)
                else:
                    df_config = pd.DataFrame(columns=["fold_num", "regime", "uploaded_file_name", "batch_job_name", "part_num"])
                df_config = pd.concat([df_config, pd.DataFrame([{
                    "fold_num": fold_num,
                    "regime": regime,
                    "uploaded_file_name": uploaded_file_name,
                    "batch_job_name": batch_job_name,
                    "part_num": part_num
                }])], ignore_index=True)
                # save config file
                os.makedirs(os.path.dirname(config_path), exist_ok=True)
                df_config.to_csv(config_path, index=False)
                part_num += 1
        else:
            fold_gemini_input_path = f"{gemini_input_path}/fold_{fold_num}/input_test_fold={fold_num}_regime={regime}.json"
            print(f"Processing fold {fold_num}, regime {regime}, file: {fold_gemini_input_path}")
            uploaded_file_name = upload_file_to_gemini(fold_gemini_input_path, client)
            print(f"Uploaded file name: {uploaded_file_name}")
            batch_job_name = create_batch_job(uploaded_file_name, client)
            print(f"Created batch job for fold {fold_num}, regime {regime}")
            # add to config file (csv) if exists, otherwise create new
            if os.path.exists(config_path):
                df_config = pd.read_csv(config_path)
            else:
                df_config = pd.DataFrame(columns=["fold_num", "regime", "uploaded_file_name", "batch_job_name"])
            df_config = pd.concat([df_config, pd.DataFrame([{
                "fold_num": fold_num,
                "regime": regime,
                "uploaded_file_name": uploaded_file_name,
                "batch_job_name": batch_job_name
            }])], ignore_index=True)
            # save config file
            os.makedirs(os.path.dirname(config_path), exist_ok=True)
            df_config.to_csv(config_path, index=False)



def rerun_what_did_not_run(client, input_base_path, output_base_path, origianl_config_path: str, new_config_path: str, divided_into_parts: bool = False):
    # Rerun batch jobs that did not complete successfully, based on original config file.
    df_original_config = pd.read_csv(origianl_config_path)
    if divided_into_parts:
        df_new_config = pd.DataFrame(columns=["fold_num", "regime", "uploaded_file_name", "batch_job_name", "part_num"])
    else:
        df_new_config = pd.DataFrame(columns=["fold_num", "regime", "uploaded_file_name", "batch_job_name"])

    # Ensure target directory exists before we start writing incremental updates.
    new_config_dir = os.path.dirname(new_config_path)
    if new_config_dir:
        os.makedirs(new_config_dir, exist_ok=True)

    for row in tqdm(df_original_config.itertuples(), total=len(df_original_config), desc="Rerunning incomplete jobs"):
        fold_num = row.fold_num
        regime = row.regime

        # Check if output file exists
        if divided_into_parts:
            part_num = row.part_num
            output_file_path_prefix = f"{output_base_path}/fold_{fold_num}/results_test_fold={fold_num}_regime={regime}_part_{part_num}"
        else:
            output_file_path_prefix = f"{output_base_path}/fold_{fold_num}/results_test_fold={fold_num}_regime={regime}"
        
        output_raw_file = output_file_path_prefix + "_raw.jsonl"
        output_concise_file = output_file_path_prefix + "_concise.csv"
        if os.path.exists(output_concise_file):
            print(f"Output file already exists for fold {fold_num}, regime {regime}. Skipping...")
            # check there is no error in the concise file
            df_concise = pd.read_csv(output_concise_file)
            if (df_concise["response_or_error"] == "error").any():
                print(f"However, found errors in concise output file for fold {fold_num}, regime {regime}. Rerunning the job.")
            else:
                continue
        elif not os.path.exists(output_raw_file):
            raise Exception(f"Raw output file does not exist for fold {fold_num}, regime {regime}. Cannot determine if job completed successfully.")

        # otherwise, meaning raw output file exists but concise output file does not exist, we need to rerun the job
        if divided_into_parts:
            print(f"Rerunning batch job for fold {fold_num}, regime {regime}, part {part_num}")
        else:
            print(f"Rerunning batch job for fold {fold_num}, regime {regime}")
        # Re-upload the input file to Gemini
        if divided_into_parts:
            input_file_path = f"{input_base_path}/fold_{fold_num}/input_test_fold={fold_num}_regime={regime}_part_{part_num}.json"
        else:
            input_file_path = f"{input_base_path}/fold_{fold_num}/input_test_fold={fold_num}_regime={regime}.json"

        new_uploaded_file_name = upload_file_to_gemini(input_file_path, client)
        # Create a new batch job
        new_batch_job_name = create_batch_job(new_uploaded_file_name, client)
        if divided_into_parts:
            print(f"Created new batch job: {new_batch_job_name} for fold {fold_num}, regime {regime}, part {part_num}")
        else:
            print(f"Created new batch job: {new_batch_job_name} for fold {fold_num}, regime {regime}")

        # Add to new config dataframe
        dict_to_add = {
            "fold_num": fold_num,
            "regime": regime,
            "uploaded_file_name": new_uploaded_file_name,
            "batch_job_name": new_batch_job_name
        }
        if divided_into_parts:
            dict_to_add["part_num"] = part_num
        df_new_config = pd.concat([df_new_config, pd.DataFrame([dict_to_add])], ignore_index=True)

        # Save new config file after each rerun job is created so progress is persisted incrementally.
        df_new_config.to_csv(new_config_path, index=False)


    # Final message to confirm completion (file is already kept up to date inside the loop).
    print(f"Saved new config file with rerun jobs to: {new_config_path}")


        


def main(config_choice: str):
    configs = {"few_shot": {"divided_into_parts": True, "gemini_input_path": "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_batch_input/Gemini_few_shot_batch_input/10_train_in_few-shot"},
               "arbitrary": {"divided_into_parts": False, "gemini_input_path": "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_batch_input/Gemini_arbitrary_batch_input"}}
    curr_config = configs[config_choice]
    # create batch jobs for all folds and regimes, and save config file
    client = genai.Client(api_key=GEMINI_API_KEY)
    # gemini_input_path = "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_batch_input/Gemini_zero_shot_batch_input"
    gemini_input_path = curr_config["gemini_input_path"]
    config_path = f"{gemini_input_path}/config_batch_jobs.csv"
    for fold_num in tqdm(range(10), desc="Folds"):
        create_prompts_fold(fold_num, gemini_input_path, client, config_path, divided_into_parts=curr_config["divided_into_parts"])
    print("Finished creating batch jobs for all folds.")


def main_rerun(config_choice: str):
    configs = {"few_shot": {"divided_into_parts": True, "input_base_path": "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_batch_input/Gemini_few_shot_batch_input/10_train_in_few-shot", "output_base_path": "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_output/few_shot/10_train_in_few-shot"},
               "few_shot2": {"divided_into_parts": True, "input_base_path": "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_batch_input/Gemini_few_shot_batch_input/10_train_in_few-shot", "output_base_path": "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_output/few_shot/10_train_in_few-shot", "version_num": "2"},
               "few_shot3": {"divided_into_parts": True, "input_base_path": "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_batch_input/Gemini_few_shot_batch_input/10_train_in_few-shot", "output_base_path": "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_output/few_shot/10_train_in_few-shot", "version_num": "3"},
               "arbitrary": {"divided_into_parts": False, "input_base_path": "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_batch_input/Gemini_arbitrary_batch_input", "output_base_path": "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_batch_output/Gemini_arbitrary_batch_output"}}
    curr_config = configs[config_choice]
    client = genai.Client(api_key=GEMINI_API_KEY)
    input_base_path = curr_config["input_base_path"]
    output_base_path = curr_config["output_base_path"]
    original_config_path = f"{input_base_path}/config_batch_jobs.csv"
    if "version_num" in curr_config:
        version_num = curr_config["version_num"]
        new_config_path = f"{input_base_path}/config_batch_jobs_rerun_v{version_num}.csv"
    else:
        new_config_path = f"{input_base_path}/config_batch_jobs_rerun.csv"
    rerun_what_did_not_run(client, input_base_path, output_base_path, original_config_path, new_config_path, divided_into_parts=curr_config["divided_into_parts"])

    
if __name__ == "__main__":
    # get from args whether to run main or main_rerun via --rerun boolian argument
    parser = argparse.ArgumentParser()
    parser.add_argument('--rerun', help='Whether to rerun incomplete jobs', required=True)
    parser.add_argument('--config_choice', type=str, choices=['few_shot', 'arbitrary', 'few_shot2', 'few_shot3'], required=True, help='Which configuration to use')
    args = parser.parse_args()
    if not args.rerun:
        main(args.config_choice)
    else:
        main_rerun(args.config_choice)