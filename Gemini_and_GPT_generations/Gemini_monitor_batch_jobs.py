import time
from tqdm import tqdm

import pandas as pd
from API_keys import GEMINI_API_KEY
from google import genai


def monitor_batch_jobs(client, job_names: list[str]):
    # Monitors the status of batch jobs given their names.
    completed_states = set(
        [
            "JOB_STATE_SUCCEEDED",
            "JOB_STATE_FAILED",
            "JOB_STATE_CANCELLED",
            "JOB_STATE_EXPIRED",
        ]
    )

    pending_jobs = list(job_names)
    while pending_jobs:
        next_round = []
        for job_name in tqdm(pending_jobs):
            batch_job = client.batches.get(name=job_name)
            state = batch_job.state.name
            print(f"Job {job_name} state: {state}")
            if state in completed_states:
                print(f"Job {job_name} finished with state: {state}")
                if state == "JOB_STATE_FAILED":
                    print(f"Error: {batch_job.error}")
            else:
                next_round.append(job_name)
        if next_round:
            print(
                f"Still waiting on {len(next_round)} job(s). Sleeping 30 seconds before next check..."
            )
            time.sleep(30)
        pending_jobs = next_round


def main():
    # monitor batch jobs based on configuration file
    configs = {"few_shot": {"ignore_fold_0": False, "config_path": "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_batch_input/Gemini_few_shot_batch_input/10_train_in_few-shot/config_batch_jobs.csv"},
               "arbitrary": {"ignore_fold_0": False, "config_path": "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_batch_input/Gemini_arbitrary_batch_input/config_batch_jobs.csv"},
               "few_shot_rerun": {"ignore_fold_0": False, "config_path": "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_batch_input/Gemini_few_shot_batch_input/10_train_in_few-shot/config_batch_jobs_rerun.csv"},
               "few_shot_rerun_2": {"ignore_fold_0": False, "config_path": "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_batch_input/Gemini_few_shot_batch_input/10_train_in_few-shot/config_batch_jobs_rerun_v2.csv"},
               "few_shot_rerun_3": {"ignore_fold_0": False, "config_path": "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_batch_input/Gemini_few_shot_batch_input/10_train_in_few-shot/config_batch_jobs_rerun_v3.csv"}}
    curr_config = configs["few_shot_rerun_3"]
    ignore_fold_0 = curr_config["ignore_fold_0"]  # whether to ignore fold 0 jobs
    client = genai.Client(api_key=GEMINI_API_KEY)
    config_path = curr_config["config_path"]
    df_config = pd.read_csv(config_path)
    if ignore_fold_0:
        df_config = df_config[df_config["fold_num"] != 0]
    job_names = df_config["batch_job_name"].dropna().tolist()
    if not job_names:
        print("No batch jobs to monitor.")
        return

    monitor_batch_jobs(client, job_names)


if __name__ == "__main__":
    main()
