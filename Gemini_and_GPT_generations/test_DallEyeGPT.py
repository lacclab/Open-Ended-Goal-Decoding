import multiprocessing
import os

import pandas as pd
from API_keys import OPENAI_API_KEY
from openai import OpenAI
from tqdm import tqdm


def _mp_worker(args):
    """Worker function for multiprocessing. Must be at module level for pickling."""
    i, conversation, model_id = args
    try:
        # create client inside worker process
        local_client = OpenAI(api_key=OPENAI_API_KEY)
        completion = local_client.chat.completions.create(
            model=model_id, messages=conversation
        )
        return {
            "conversation_index": i,
            "output": completion.choices[0].message.content,
            "messages": conversation,
            "status": "success",
        }
    except Exception as e:
        return {
            "conversation_index": i,
            "output": None,
            "messages": conversation,
            "status": "error",
            "error": str(e),
        }


def test_model(
    model_id, messages: list[list], client, remove_assitant_response=False
) -> list[dict]:
    # Test the fine-tuned model: messages is a list of conversations
    new_messasges = []
    if remove_assitant_response:
        for conversation in messages:
            conversation = [msg for msg in conversation if msg["role"] != "assistant"]
            new_messasges.append(conversation)
    else:
        new_messasges = messages

    results = []
    successful_count = 0

    # Optionally run in parallel (processes) while keeping outputs ordered.
    parallel = True
    n_workers = 30

    if not parallel:
        with tqdm(new_messasges, desc="Testing conversations", unit="conv") as pbar:
            for i, conversation in enumerate(pbar):
                try:
                    completion = client.chat.completions.create(
                        model=model_id, messages=conversation
                    )
                    result = {
                        "conversation_index": i,
                        "output": completion.choices[0].message.content,
                        "messages": conversation,
                        "status": "success",
                    }
                    successful_count += 1
                except Exception as e:
                    result = {
                        "conversation_index": i,
                        "output": None,
                        "messages": conversation,
                        "status": "error",
                        "error": str(e),
                    }

                results.append(result)
    else:
        # Use multiprocessing.Pool. Create a fresh OpenAI client inside each worker to avoid pickling it.

        # Include model_id in task tuple
        tasks = [
            (i, conversation, model_id) for i, conversation in enumerate(new_messasges)
        ]

        pool = multiprocessing.Pool(processes=n_workers)
        try:
            # imap preserves input order
            for result in tqdm(
                pool.imap(_mp_worker, tasks),
                total=len(tasks),
                desc="Testing conversations",
                unit="conv",
            ):
                results.append(result)
                if result["status"] == "success":
                    successful_count += 1
        finally:
            pool.close()
            pool.join()

    print(f"Successful: {successful_count}/{len(new_messasges)}")
    return results


def test_model_from_file(
    model_id, test_file_path: str, openai_client, remove_assitant_response=False
) -> list[dict]:
    test_data = pd.read_json(test_file_path, lines=True)
    messages = test_data["messages"].tolist()
    return test_model(model_id, messages, openai_client, remove_assitant_response)


if __name__ == "__main__":
    DOES_HAVE_EYE_MOVEMENTS = False
    openai_client = OpenAI(api_key=OPENAI_API_KEY)
    
    if DOES_HAVE_EYE_MOVEMENTS:
        input_dir = "ln_shared_data/question-decoding-data/DalEyeGPT_Inputs/fixations_next_sac_fixations_none_paragraph_feat_word_index_word_duration_next_saccade_direction_textual_material_between/gpt_input_format_folds"
        output_dir = "ln_shared_data/question-decoding-data/DalEyeGPT_Outputs/fixations_next_sac_fixations_none_paragraph_feat_word_index_word_duration_next_saccade_direction_textual_material_between/fine_tune_results"
        ids_file_path = "notebooks/question-decoding/outputs/fine_tune_ids_DallEyeGPT.csv"
    else:
        input_dir = "ln_shared_data/question-decoding-data/DalEyeGPT_only_text_input"
        output_dir = "ln_shared_data/question-decoding-data/DalEyeGPT_only_text_output/fine_tune_results"
        ids_file_path = "notebooks/question-decoding/outputs/fine_tune_ids_DallEyeGPT_only_text.csv"

    
    finetune_ids = pd.read_csv(ids_file_path)
    for fold_num in range(10):
        matches = finetune_ids.loc[
            finetune_ids["fold_num"] == fold_num, "fine_tuned_model"
        ]
        assert len(matches) == 1, (
            f"Expected exactly one fine_tuned_model for fold {fold_num}, got {len(matches)}"
        )
        model_name = matches.values[0]

        test_path = f"{input_dir}/fold_{fold_num}/text_scanpaths_test_fold={fold_num}_regime=all.jsonl"
        outputs = test_model_from_file(
            model_name, test_path, openai_client, remove_assitant_response=True
        )
        test_output_path = (
            f"{output_dir}/fold_{fold_num}/results_test_fold={fold_num}_regime=all.csv"
        )
        os.makedirs(f"{output_dir}/fold_{fold_num}", exist_ok=True)
        pd.DataFrame(outputs).to_csv(test_output_path, index=False)
