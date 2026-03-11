import json
import os
import re
from tqdm import tqdm


class BatchResultsRetrievalError(Exception):
    # Custom exception for batch results retrieval errors
    pass


class EmptyOutputError(Exception):
    # Custom exception for empty output errors
    def __init__(self, message, result_json):
        super().__init__(message)
        self.result_json = result_json


def retrieve_and_save_results(
    batch_job_name: str,
    output_file_raw: str,
    output_file_concise: str,
    output_file_cleaned: str,
    merged_file_path: str,
    original_input_path: str,
    client,
    empty_input_paths: str,
):
    # Retrieves results of a completed batch job and saves them to specified files. the raw results are saved in JSONL format,
    # and a concise CSV summary is also created for the key + generated question.
    batch_job = client.batches.get(name=batch_job_name)

    if batch_job.state.name != "JOB_STATE_SUCCEEDED":
        raise BatchResultsRetrievalError(
            f"Batch job {batch_job_name} did not succeed. Current state: {batch_job.state.name}"
        )

    if not (batch_job.dest and batch_job.dest.file_name):
        raise BatchResultsRetrievalError(
            f"Batch job {batch_job_name} does not have a valid destination file."
        )

    # Results are in a file
    result_file_name = batch_job.dest.file_name
    print(f"Results are in file: {result_file_name}")

    print("Downloading result file content...")
    file_content = client.files.download(file=result_file_name)
    # Process file_content (bytes) as needed
    file_content = file_content.decode("utf-8")
    results = [json.loads(line) for line in file_content.strip().split("\n") if line]
    os.makedirs(os.path.dirname(output_file_raw), exist_ok=True)
    with open(output_file_raw, "w") as f:
        for result in results:
            f.write(json.dumps(result) + "\n")

    # Create a concise CSV output
    concise_results = []
    for result in results:
        key = result["key"]
        participant_id = key.split("-")[0]
        unique_paragraph_id = key.split("-")[1]
        if "response" not in result:
            response_or_error = "error"
            generated_question = None
        else:
            response = result["response"]
            assert len(response["candidates"]) == 1, (
                "Expected exactly one candidate per response."
            )
            if "parts" not in response["candidates"][0]["content"]:
                raise EmptyOutputError(
                    f"No parts found in response for participant {participant_id}, paragraph {unique_paragraph_id}. Saving to empty inputs.",
                    result,
                )
            parts = response["candidates"][0]["content"]["parts"]
            assert len(parts) == 1, "Expected exactly one part in the response content."
            generated_question = parts[0]["text"]
            response_or_error = "response"
        concise_results.append(
            {
                "participant_id": participant_id,
                "unique_paragraph_id": unique_paragraph_id,
                "response_or_error": response_or_error,
                "generated_question": generated_question,
            }
        )
    os.makedirs(os.path.dirname(output_file_concise), exist_ok=True)
    df_concise = pd.DataFrame(concise_results)
    df_concise.to_csv(output_file_concise, index=False)
    # clean output file (outputs not in format)
    clean_gemini_output_file(output_file_concise, output_file_cleaned)

    # merge with input data file
    merge_with_input_data(output_file_cleaned, original_input_path, merged_file_path)


def average_max_total_tokens(
    raw_gemini_output_file_path: str, client
) -> tuple[float, int]:
    # Computes the average and maximum total token counts (input + output) from the raw Gemini output file (for pricing).
    with open(raw_gemini_output_file_path, "r") as f:
        lines = f.readlines()
    max_total_tokens = 0
    sum_tokens = 0
    for line in lines:
        result = json.loads(line)
        total_tokens = result["response"]["usageMetadata"]["totalTokenCount"]
        if total_tokens > max_total_tokens:
            max_total_tokens = total_tokens
        sum_tokens += total_tokens
    avg_tokens = sum_tokens / len(lines)
    print(f"Average total tokens (input + output): {avg_tokens}")
    print(f"Maximum total tokens (input + output): {max_total_tokens}")
    return avg_tokens, max_total_tokens


def clean_gemini_output_file(
    input_concise_csv_path: str, cleaned_output_file_path: str
):
    # Cleans Gemini generations by stripping analysis paragraphs and keeping only the final question.

    def normalize_question(raw_text: str) -> str:
        # take last line. Remvoe the following if exists:
        # 1) **Qestion:** or **Question?** or **Question**
        # 2) Only at prefix, remove Question or Question:
        # 3) If starts and ends with ** (before or after temoving the Question prefix), remove them
        if not raw_text:
            raise ValueError("No candidate question found in the text - no change made")
        stripped = raw_text.strip()
        if not stripped:
            raise ValueError("No candidate question found in the text - no change made")
        lines = [line.strip() for line in stripped.splitlines() if line.strip()]
        last_line = lines[-1]
        # Remove question marker at the start
        question_marker_pattern = re.compile(r"(?i)^(\*\*)?question[:?](\*\*)?\s*")
        last_line = question_marker_pattern.sub("", last_line)
        # Remove surrounding ** if present
        if last_line.startswith("**") and last_line.endswith("**"):
            last_line = last_line[2:-2].strip()
        if not last_line:
            raise ValueError("No candidate question found in the text - no change made")
        return re.sub(r"\s+", " ", last_line).strip()

    df = pd.read_csv(input_concise_csv_path)

    def clean_cell(cell):
        if isinstance(cell, str):
            if "\n" not in cell:
                return cell
            return normalize_question(cell)
        return cell

    df["generated_question"] = df["generated_question"].apply(clean_cell)

    os.makedirs(os.path.dirname(cleaned_output_file_path), exist_ok=True)
    df.to_csv(cleaned_output_file_path, index=False)


def count_errors(output_folder: str) -> int:
    # Counts the number of errors in the concise CSV output file within the specified folder.
    # get all concise csv files in the first-order subfolders
    concise_csv_files = []
    for root, dirs, files in os.walk(output_folder):
        for file in files:
            if file.endswith("_concise.csv"):
                concise_csv_files.append(os.path.join(root, file))
    total_errors = 0
    for csv_file in concise_csv_files:
        df = pd.read_csv(csv_file)
        num_errors = (df["response_or_error"] == "error").sum()
        total_errors += num_errors
        print(f"File: {csv_file}, Errors: {num_errors}")
    print(f"Total errors across all files: {total_errors}")
    return total_errors


def merge_with_input_data(
    cleaned_output_file_path: str,
    input_test_file_path: str,
    merged_output_file_path: str,
):
    # Merges the cleaned Gemini output with the original input test data with its metadata
    df_output = pd.read_csv(cleaned_output_file_path)
    df_input = pd.read_csv(input_test_file_path).drop(
        columns=["text", "system_message"]
    )

    df_merged = pd.merge(
        df_output, df_input, on=["participant_id", "unique_paragraph_id"], how="left"
    )

    os.makedirs(os.path.dirname(merged_output_file_path), exist_ok=True)
    df_merged.to_csv(merged_output_file_path, index=False)


def concat_all_parts(merged_file_paths: list[str], final_merged_file_path: str):
    # Concatenates all parts of merged files into a single final merged file.
    df_list = [pd.read_csv(file_path) for file_path in merged_file_paths]
    df_final = pd.concat(df_list, ignore_index=True)
    os.makedirs(os.path.dirname(final_merged_file_path), exist_ok=True)
    df_final.to_csv(final_merged_file_path, index=False)


def save_empty_content(
    result: dict, fold: int, regime: str, empty_input_paths: str, part_num: int = None
):
    if part_num is None:
        raise NotImplementedError("Didn't handle non-divided to parts empty content.")
    if "parts" not in result["response"]["candidates"][0]["content"]:
        # add fold, regime, part_num to result
        result["fold_num"] = fold
        result["regime"] = regime
        result["part_num"] = part_num
        # write to empty input paths or create it
        with open(empty_input_paths, "a") as f:
            f.write(json.dumps(result) + "\n")


def main():
    # retrieve batch job results based on configuration file
    config_options = {"few_shot": {"ignore_fold_0": False, "divided_to_parts": True, 
                                   "retrieve_results": True, "do_concatenation_of_parts": True, 
                                   "gemini_output_prefix": "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_output/few_shot/10_train_in_few-shot", 
                                   "gemini_input_prefix": "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_batch_input/Gemini_few_shot_batch_input/10_train_in_few-shot"},
                      "few_shot_rerun": {"ignore_fold_0": False, "divided_to_parts": True, 
                                   "retrieve_results": True, "do_concatenation_of_parts": False, 
                                   "gemini_output_prefix": "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_output/few_shot/10_train_in_few-shot", 
                                   "gemini_input_prefix": "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_batch_input/Gemini_few_shot_batch_input/10_train_in_few-shot",
                                   "config_path": "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_batch_input/Gemini_few_shot_batch_input/10_train_in_few-shot/config_batch_jobs_rerun.csv"},
                      "few_shot_only_concat": {"ignore_fold_0": False, "divided_to_parts": True, 
                                   "retrieve_results": False, "do_concatenation_of_parts": True, 
                                   "gemini_output_prefix": "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_output/few_shot/10_train_in_few-shot", 
                                   "gemini_input_prefix": "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_batch_input/Gemini_few_shot_batch_input/10_train_in_few-shot"},
                      "arbitrary": {"ignore_fold_0": False, "divided_to_parts": False, 
                                    "retrieve_results": True, "do_concatenation_of_parts": False, 
                                    "gemini_output_prefix": "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_output/arbitrary", 
                                    "gemini_input_prefix": "ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_batch_input/Gemini_arbitrary_batch_input"}}
    for i in range(2, 4):
        config_options[f"few_shot_rerun_{i}"] = config_options["few_shot_rerun"].copy()
        config_options[f"few_shot_rerun_{i}"]["config_path"] = f"ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_batch_input/Gemini_few_shot_batch_input/10_train_in_few-shot/config_batch_jobs_rerun_v{i}.csv"
    config = config_options["few_shot_only_concat"]
    ignore_fold_0 = config["ignore_fold_0"]  # whether to ignore fold 0 jobs
    divided_to_parts = config["divided_to_parts"]  # whether the jobs were divided to parts
    retrieve_results = config["retrieve_results"]  # whether to retrieve results or just do concatenation
    do_concatenation_of_parts = config["do_concatenation_of_parts"]  # whether to concatenate all parts after retrieval
    gemini_output_prefix = config["gemini_output_prefix"]
    gemini_input_prefix = config["gemini_input_prefix"]
    empty_input_paths = f"{gemini_output_prefix}/error_outputs.jsonl"
    os.makedirs(os.path.dirname(empty_input_paths), exist_ok=True)

    client = genai.Client(api_key=GEMINI_API_KEY)
    if "config_path" in config:
        config_path = config["config_path"]
    else:
        config_path = f"{gemini_input_prefix}/config_batch_jobs.csv"
    df_config = pd.read_csv(config_path)
    if ignore_fold_0:
        df_config = df_config[df_config["fold_num"] != 0]
    job_names = df_config["batch_job_name"].dropna().tolist()
    if not job_names:
        print("No batch jobs to retrieve results from.")
        return

    if retrieve_results:
        # Iterate over each job in the configuration and retrieve results
        for row in tqdm(df_config.itertuples(), total=len(df_config)):
            job_name = row.batch_job_name
            fold_num = row.fold_num
            regime = row.regime
            if divided_to_parts:
                part_num = row.part_num

            paths_prefix = f"{gemini_output_prefix}/fold_{fold_num}/results_test_fold={fold_num}_regime={regime}" + (f"_part_{part_num}" if divided_to_parts else "")
            output_file_raw, output_file_concise, output_file_cleaned, merged_file_path = (f"{paths_prefix}_{ending}" for ending in ["raw.jsonl", "concise.csv", "cleaned.csv", "merged.csv"])
            original_input_path = f"ln_shared_data/question-decoding-data/DalEyeGPT_Inputs/fixations_next_sac_fixations_none_paragraph_feat_word_index_word_duration_next_saccade_direction_textual_material_between/folds/fold_{fold_num}/text_scanpaths_test_fold={fold_num}_regime={regime}.csv"
            try:
                retrieve_and_save_results(
                    job_name,
                    output_file_raw,
                    output_file_concise,
                    output_file_cleaned,
                    merged_file_path,
                    original_input_path,
                    client,
                    empty_input_paths,
                )
                print(
                    f"Results for job {job_name} saved to {output_file_raw} and {output_file_concise}"
                )
            except BatchResultsRetrievalError as e:
                print(f"Error retrieving results for job {job_name}: {e}")
            except EmptyOutputError as e:
                result = e.result_json
                save_empty_content(
                    result,
                    fold_num,
                    regime,
                    empty_input_paths,
                    part_num if divided_to_parts else None,
                )
                print(f"Empty output for job {job_name}: {e}")

    if do_concatenation_of_parts:
        if divided_to_parts:
            # Concatenate all parts for each fold and regime
            for fold_num in df_config["fold_num"].unique():
                df_fold = df_config[df_config["fold_num"] == fold_num]
                for regime in df_fold["regime"].unique():
                    merged_file_paths = []
                    df_regime = df_fold[df_fold["regime"] == regime]
                    for row in df_regime.itertuples():
                        part_num = row.part_num
                        paths_prefix = f"{gemini_output_prefix}/fold_{fold_num}/results_test_fold={fold_num}_regime={regime}_part_{part_num}"
                        merged_file_path = f"{paths_prefix}_merged.csv"
                        merged_file_paths.append(merged_file_path)
                    final_merged_file_path = f"{gemini_output_prefix}/fold_{fold_num}/results_test_fold={fold_num}_regime={regime}_all_parts_merged.csv"
                    concat_all_parts(merged_file_paths, final_merged_file_path)
                    print(
                        f"Concatenated all parts for fold {fold_num}, regime {regime} into {final_merged_file_path}"
                    )


if __name__ == "__main__":
    main()
    # count_errors("ln_shared_data/question-decoding-data/Gemini_zero_and_few_shot_output/few_shot/10_train_in_few-shot")