import pandas as pd
from API_keys import OPENAI_API_KEY
from openai import OpenAI


def monitor_job(job_id, client):
    """Monitor fine-tuning job progress"""

    job = client.fine_tuning.jobs.retrieve(job_id)
    print(f"Status: {job.status}")

    if job.status in ["succeeded", "failed"]:
        return job

    # List latest events
    events = client.fine_tuning.jobs.list_events(fine_tuning_job_id=job_id, limit=5)
    for event in events.data:
        print(f"Event: {event.message}")

    return job


if __name__ == "__main__":
    DOES_HAVE_EYE_MOVEMENTS = False
    openai_client = OpenAI(api_key=OPENAI_API_KEY)

    if DOES_HAVE_EYE_MOVEMENTS:
        ids_file_path = "notebooks/question-decoding/outputs/fine_tune_ids_DallEyeGPT.csv"
    else:
        ids_file_path = "notebooks/question-decoding/outputs/fine_tune_ids_DallEyeGPT_only_text.csv"

    finetune_ids = pd.read_csv(ids_file_path)

    # Ensure column exists
    if "fine_tuned_model" not in finetune_ids.columns:
        finetune_ids["fine_tuned_model"] = ""

    for fold_num in range(10):
        rows = finetune_ids.loc[finetune_ids["fold_num"] == fold_num]
        if rows.empty:
            print(f"No entry for fold {fold_num}")
            continue

        job_id = rows["fine_tune_job_id"].values[0]
        job = monitor_job(job_id, openai_client)

        if job.status == "succeeded":
            fine_tuned_model = getattr(job, "fine_tuned_model", "")
            print(f"Fine-tuned model ID: {fine_tuned_model}")
            finetune_ids.loc[
                finetune_ids["fold_num"] == fold_num, "fine_tuned_model"
            ] = fine_tuned_model
        else:
            print(f"Fine-tuning status for fold {fold_num}: {job.status}")
            finetune_ids.loc[
                finetune_ids["fold_num"] == fold_num, "fine_tuned_model"
            ] = ""

        # Persist updates after each fold
        finetune_ids.to_csv(ids_file_path, index=False)
        # sleep(30)
