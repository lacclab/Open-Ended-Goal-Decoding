# Instructions for recreating results of DalEyeGPT and Gemini-3
* Run `notebooks/question-decoding/question-decoding_scanpath-syntax_GPT.py`
* Run `notebooks/question-decoding/arbitrary_question_generation_gpt.py` (only required if interested in GPT_only_text or Gemini_arbitrary)
* Further instructions are in the independent sections "Getting GPT generated questions" or "Getting Gemini generated questions".


# Getting GPT generated questions

## Important notes
* Before running any file, verify paths and configs in each script `main` block.
* API key must be available via `API_keys.py` (`OPENAI_API_KEY`).
* Most scripts switch between two setups using `DOES_HAVE_EYE_MOVEMENTS`:
	* `True` -> DalEyeGPT inputs with eye-movement features.
	* `False` -> paragraph-only (text-only) pipeline.

## Creating examples
Create GPT fine-tuning input files (`.jsonl`) from the fold CSV files:
* For eye-movement + text prompts: run `create_data_for_DallEyeGPT.py`.
* For paragraph-only prompts: run `create_data_GPT_only_text.py`.

Both scripts generate per-fold train/val/test jsonl files (and sample files when enabled).

## Uploading and creating fine-tune jobs
Run `fine_tune_DallEyeGPT.py` after setting:
* `DOES_HAVE_EYE_MOVEMENTS`
* `MODEL_NAME` (currently `gpt-4o-mini-2024-07-18` in script)
* `input_dir` and `ids_file_path` (set automatically from the flag)

The script uploads train/val files to OpenAI and creates one fine-tuning job per fold. It appends job metadata to:
* `notebooks/question-decoding/outputs/fine_tune_ids_DallEyeGPT.csv` (eye-movement), or
* `notebooks/question-decoding/outputs/fine_tune_ids_DallEyeGPT_only_text.csv` (text-only).

## Monitor jobs
Run `monitor_DallEyeGPT.py` with matching `DOES_HAVE_EYE_MOVEMENTS`.

It checks each fold's fine-tune job status and updates the same IDs CSV with the `fine_tuned_model` value when a job succeeds.

## Retrieve model outputs
Run `test_DallEyeGPT.py` with matching `DOES_HAVE_EYE_MOVEMENTS`.

It loads the fold test file, removes assistant answers for inference, runs the fold-specific fine-tuned model, and saves results to path in parameter `output_dir` 

## Merge outputs with metadata
Run `merge_GPT_generations_with_metadata.py` to combine generated outputs with original test metadata (for being in the evaluation format).


# Getting Gemini generated questions

## Important notes
* Before running any file, verify paths and configs in each script `main` block.
* API key must be available via `API_keys.py` (`GEMINI_API_KEY`).
* Gemini generation here is batch-based (upload file -> create batch job -> retrieve output).

## Creating examples
Create Gemini batch input files (`.json` JSONL-style lines) from fold CSV files:
* Zero-shot prompts: run `Gemini_zero_shot_create_input_batch_files.py`.
* Few-shot prompts: run `Gemini_few_shot_examples_create.py`.
* Paragraph-only arbitrary prompts: run `Gemini_arbitrary_create_input_batch_files.py`.

The few-shot flow can split outputs into parts (`*_part_<n>.json`), with 10 prompts per part in the current config, for staying in the file limit size.

## Uploading to google
Run `Gemini_zero_and_few_shot_generate_questions.py` to upload each input file and create Gemini batch jobs.

Set `--rerun=false`, `--config_choice` from: `few_shot`, `arbitrary`, `few_shot2`, `few_shot3` (see script configs). Job metadata is saved in `config_batch_jobs.csv` under the selected input folder.

## Monitor jobs
Run `Gemini_monitor_batch_jobs.py` to poll batch job states until all jobs reach a terminal state.

The script reads job names from a selected `config_batch_jobs.csv` path in its `main()` configuration.

## Retrieve results
Run `Gemini_retrieve_results.py` with the matching config to download completed jobs and generate:
* _raw.jsonl (complete API response),
* _concise.csv (participant/paragraph IDs and generated questions)
* _cleaned.csv (questions normalized to final question text),
* _merged.csv (results combined with original input metadata),
* optionally _all_parts_merged.csv (concatenated merged files when divided to parts).
Errors and empty outputs are logged separately (`response_or_error == "error"` and `error_outputs.jsonl`).

## Dealing with errors
If retrieval has errors or empty outputs, rerun incomplete jobs with `Gemini_zero_and_few_shot_generate_questions.py` in rerun mode (param `--rerun=true`), then run `Gemini_retrieve_results.py` again with the matching rerun config (`few_shot_rerun`, `few_shot_rerun_2`, or `few_shot_rerun_3` in retrieval script). Note there might be overriding, so it is recommended having backup of the results.