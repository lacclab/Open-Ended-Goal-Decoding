import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from loguru import logger
from tap import Tap
from tqdm import tqdm
from trl import DataCollatorForCompletionOnlyLM, SFTConfig, SFTTrainer
from unsloth import FastLanguageModel, add_new_tokens, is_bfloat16_supported
from unsloth.chat_templates import get_chat_template

import wandb

tqdm.pandas()

max_seq_length = 16384  # 4096 for Llama 2, 8192 for Llama 2-70B

SYSTEM_MESSAGES = {
    "SYSTEM_MESSAGE_BOTH_1": """Task Description:

You will be given data from an eye-tracking for reading experiment in which participants first read a question about a paragraph, then read the paragraph, and finally answered the question. 

Input: You will be provided with a paragraph and eye movements of a single participant over that paragraph. 
Output: Your task is to generate the question that was presented to the participant prior to reading the paragraph.

Eye Movements Representation:
You will receive the eye movements data for the paragraph formatted as two lists of word-level and fixation-level features:
[fixated word index, fixated word, fixation duration in ms, direction of next saccade (backward / within / forward)]
[word index, word, total fixation duration in ms, incoming forward saccades, incoming backward saccades, outgoing forward saccades, outgoing backward saccades]


Instructions:
Output only the original question presented to the reader, matching it as best as you can. DO NOT include any additional commentary or explanation.
""",
    "SYSTEM_MESSAGE_FIXATION_1": """Task Description:

You will be given data from an eye-tracking for reading experiment in which participants first read a question about a paragraph, then read the paragraph, and finally answered the question. 

Input: You will be provided with a paragraph and eye movements of a single participant over that paragraph. 
Output: Your task is to generate the question that was presented to the participant prior to reading the paragraph.

Eye Movements Representation:
You will receive the eye movements data for the paragraph formatted as a list of fixation-level features:
[fixated word index, fixated word, fixation duration in ms, direction of next saccade (backward / within / forward)]

Instructions:
Output only the original question presented to the reader, matching it as best as you can. DO NOT include any additional commentary or explanation.
""",
    "SYSTEM_MESSAGE_WORD_1": """Task Description:

You will be given data from an eye-tracking for reading experiment in which participants first read a question about a paragraph, then read the paragraph, and finally answered the question. 

Input: You will be provided with a paragraph and eye movements of a single participant over that paragraph. 
Output: Your task is to generate the question that was presented to the participant prior to reading the paragraph.

Eye Movements Representation:
You will receive the eye movements data for the paragraph formatted as a list of word-level features:
[word index, word, total fixation duration in ms, incoming forward saccades, incoming backward saccades, outgoing forward saccades, outgoing backward saccades]

Instructions:
Output only the original question presented to the reader, matching it as best as you can. DO NOT include any additional commentary or explanation.
""",
    "SYSTEM_MESSAGE_BOTH_2": """Task Description:
Your task is to generate the exact original question a reader had in mind before reading a given paragraph. The input data is two time series composed of word-level and fixation-level features.

Input Format:
You will receive the paragraph and eye movement data formatted as two lists of features:
[[fixated word index, fixated word, fixation duration in ms, direction of next saccade (backward / within / forward)], ...]
[[word index, word, total fixation duration in ms, incoming forward saccades, incoming backward saccades, outgoing forward saccades, outgoing backward saccades], ...]

Expected Output:
Generate the exact original question provided to the reader, accurately inferred from the fixation patterns.

Instructions:
Your output must precisely match the original question presented to the reader.
Produce only the exact original question as your output.
""",
    "SYSTEM_MESSAGE_FIXATION_2": """Task Description:
Your task is to generate the exact original question a reader had in mind before reading a given paragraph. The input data is a time series composed of fixation-level features.

Input Format:
You will receive the paragraph and eye movement data formatted as a list of features:
[[fixated word index, fixated word, fixation duration in ms, direction of next saccade (backward / within / forward)], ...]

Expected Output:
Generate the exact original question provided to the reader, accurately inferred from the fixation patterns.

Instructions:
Your output must precisely match the original question presented to the reader.
Produce only the exact original question as your output.
""",
    "SYSTEM_MESSAGE_WORD_2": """Task Description:
Your task is to generate the exact original question a reader had in mind before reading a given paragraph. The input data is a time series composed of word-level features.

Input Format:
You will receive the paragraph and eye movement data formatted as a list of features:
[[word index, word, total fixation duration in ms, incoming forward saccades, incoming backward saccades, outgoing forward saccades, outgoing backward saccades], ...]

Expected Output:
Generate the exact original question provided to the reader, accurately inferred from the fixation patterns. 

Instructions:
Your output must precisely match the original question presented to the reader.
Produce only the exact original question as your output.
""",
}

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


COMPLITION_TEMPLATE_WITH_PREFIX = (
    "The reader is attempting to answer the following question: "
)
COMPLITION_TEMPLATE_NO_PREFIX = ""
RESPONE_TEMPLATE = "<|im_start|>assistant\n"

REGIME_NAMES = [
    "train",
    "new_item",
    "new_subject",
    "new_item_and_subject",
    "all",
]

REGIMES_FOR_EVAL = [
    "new_item",
    "new_subject",
    "new_item_and_subject",
]

SACCADE_TYPES_TOKENS = {
    "forward_saccade": "<fs>",
    "regression": "<rg>",
    "skip": "<sk>",
    "refixation": "<rf>",
    "return_sweep": "<rs>",
    "out_of_bounds": "<oob>",
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # For deterministic behavior (may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_data(regime_names, fold_fldr, fold, base_path=Path("."), n_limit=None):
    train_df = pd.read_csv(fold_fldr / Path(f"text_scanpaths_train_fold={fold}.csv"))
    if n_limit is not None:
        train_df = train_df.head(n_limit)
    val_dfs = {}
    test_dfs = {}
    logger.info("Loading VAL data")
    for regime_name in regime_names[1:]:
        logger.info(f"Loading {regime_name} val data")

        val_dfs[regime_name] = pd.read_csv(
            fold_fldr / Path(f"text_scanpaths_val_fold={fold}_regime={regime_name}.csv")
        )

        logger.info(f"Loaded {regime_name}: {len(val_dfs[regime_name])} samples")

        if n_limit is not None:
            val_dfs[regime_name] = val_dfs[regime_name].head(n_limit)

    logger.info("Loading TEST data")
    for regime_name in regime_names[1:]:
        logger.info(f"Loading {regime_name} test data")

        test_dfs[regime_name] = pd.read_csv(
            fold_fldr
            / Path(f"text_scanpaths_test_fold={fold}_regime={regime_name}.csv")
        )

        logger.info(f"Loaded {regime_name}: {len(test_dfs[regime_name])} samples")

        if n_limit is not None:
            test_dfs[regime_name] = test_dfs[regime_name].head(n_limit)

    return train_df, val_dfs, test_dfs


def reformat_text_to_chat_format(df, args):
    """
    'conversations': {
        {"from": "human", "value": df['text']},
        {"from": "gpt", "value": df['true_question']},
    }
    """
    logger.info("Reformatting text to chat format")
    message = SYSTEM_MESSAGES[args.system_message]
    complition_template = args.prefix_template
    # if args.text_only:
    #     message = SYSTEM_MESSAGE_FOR_PARAGRAPH_ONLY_INPUT
    # else:
    #     message = SYSTEM_MESSAGE

    df["conversations"] = [
        [
            {"from": "human", "value": message},
            {"from": "human", "value": text},
            {
                "from": "gpt",
                "value": f"{complition_template}{question}",
            },
        ]
        for text, question in zip(df["text"], df["true_question"])
    ]
    df["conversations_without_answer"] = [
        [
            {"from": "human", "value": message},
            {"from": "human", "value": text},
        ]
        for text, _ in zip(df["text"], df["true_question"])
    ]

    return df


@torch.no_grad()
def eval_model(model, train_df, val_dfs, test_dfs, tokenizer, custom_args):
    FastLanguageModel.for_inference(model)  # Enable native 2x faster inference
    complition_template = custom_args.prefix_template

    def generate_single(row):
        inputs = tokenizer.apply_chat_template(
            row["conversations_without_answer"],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(model.device)

        # Create attention mask to avoid warning about pad token == eos token
        attention_mask = torch.ones_like(inputs)

        generated_text = model.generate(
            input_ids=inputs,
            attention_mask=attention_mask,
            max_new_tokens=128,
            use_cache=True,
        )

        generated_text = tokenizer.decode(generated_text[0])

        if (
            "<|im_start|>assistant\n" in generated_text
            and "<|im_end|>" in generated_text
        ):
            generated_text = generated_text.split("<|im_start|>assistant\n")[1].split(
                "<|im_end|>"
            )[0]

        return generated_text

    def classify_single(row):
        possible_questions = [
            row["lonely_question"],
            row["couple_question_1"],
            row["couple_question_2"],
        ]
        losses = []
        labels_prefix = torch.zeros_like(
            tokenizer.apply_chat_template(
                [
                    {"from": "human", "value": custom_args.system_message},
                    {"from": "human", "value": row["text"]},
                ],
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            ).to(model.device)
        ).fill_(-100)  # -100 is the ignore index
        for q in possible_questions:
            inputs = tokenizer.apply_chat_template(
                [
                    {"from": "human", "value": custom_args.system_message},
                    {"from": "human", "value": row["text"]},
                    {"from": "gpt", "value": f"{complition_template}{q}"},
                ],
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            ).to(model.device)

            labels = torch.cat(
                [labels_prefix, inputs[:, labels_prefix.shape[1] :]], dim=1
            )  # loss is computed only on the completion part

            # Create attention mask to avoid warning about pad token == eos token
            attention_mask = torch.ones_like(inputs)

            outputs = model(inputs, labels=labels, attention_mask=attention_mask)
            losses.append(outputs.loss)

        return str(
            [torch.pow(torch.tensor(loss.item()), -1).item() for loss in losses]
        )  # the lower the loss, the higher the probability

    val_dfs_with_eval = {rg: val_dfs[rg].copy() for rg in REGIMES_FOR_EVAL}
    test_dfs_with_eval = {rg: test_dfs[rg].copy() for rg in REGIMES_FOR_EVAL}

    # for regime_name, df in tqdm(val_dfs_with_eval.items(), desc="Val"):
    #     # generate
    #     df["generated_text"] = df.progress_apply(generate_single, axis=1)
    #     # classify
    #     df["classification"] = df.progress_apply(classify_single, axis=1)

    for regime_name, df in tqdm(test_dfs_with_eval.items(), desc="Test"):
        # generate
        df["generated_text"] = df.progress_apply(generate_single, axis=1)
        # classify
        df["classification"] = df.progress_apply(classify_single, axis=1)

    return test_dfs_with_eval
    # return val_dfs_with_eval, test_dfs_with_eval


class Args(Tap):
    # Configuration "FixDurChronOriginal"
    n_limit: int | None = None
    fold_idx: int = 0
    output_dir: str = "ln_shared_data/question-decoding-data/DalEyeLlama_Scanpaths_Input2/fixations_next_sac_fixations_none_paragraph_feat_word_index_word_duration_next_saccade_direction_textual_material_between"
    add_new_tokens: bool = False
    do_train: bool = True
    text_only: bool = False
    wandb_project: str = "question_decoding_acl"
    wandb_entity: str = "lacc-lab"
    seed: int = 42

    system_message: str = ""
    prefix_template: str = COMPLITION_TEMPLATE_WITH_PREFIX  # The prfix in prompt (more instruction for Llama model)

    # trainer config
    learning_rate: int = 1e-4
    lr_scheduler_type: str = "linear"
    per_device_train_batch_size: int = 2
    gradient_accumulation_step: int = 1
    num_train_epochs: int = 2
    logging_steps: int = 1
    optim: str = "adamw_8bit"
    weight_decay: int = 0.01
    warmup_steps: int = 10


def main():
    args = Args().parse_args()
    args.output_dir = Path(args.output_dir) / Path(f"fold_{args.fold_idx}")

    set_seed(args.seed)
    wandb.init(project=args.wandb_project, entity=args.wandb_entity)

    # log args
    logger.info(f"Args: {args}")

    fold_idx = args.fold_idx
    n_limit = args.n_limit
    checkpoints_dir_path = f"{args.output_dir}/checkpoints"
    Path(checkpoints_dir_path).mkdir(parents=True, exist_ok=True)

    predictions = {
        "generated_text": [],
        "subjects": [],
        "items": [],
        "condition": [],
        "binary_label": [],
        "binary_prediction_prob": [],
        "label": [],
        "prediction_prob": [],
        "eval_regime": [],
        "eval_type": [],
        "fold_index": [],
        "ia_query": [],
        "binary_prediction": [],
        "is_correct": [],
        "level": [],
        "lonely_question": [],
        "couple_question_1": [],
        "couple_question_2": [],
    }

    logger.info(f"Fold {fold_idx}")
    fold_fldr = Path(args.output_dir) / Path(f"../folds/fold_{fold_idx}")
    train_df, val_dfs, test_dfs = load_data(
        REGIME_NAMES, fold_fldr=fold_fldr, fold=fold_idx, n_limit=n_limit
    )

    train_df = reformat_text_to_chat_format(train_df, args)
    for regime_name, df in val_dfs.items():
        val_dfs[regime_name] = reformat_text_to_chat_format(df, args)
    for regime_name, df in test_dfs.items():
        test_dfs[regime_name] = reformat_text_to_chat_format(df, args)

    # get model
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="unsloth/Meta-Llama-3.1-8B-bnb-4bit",
        max_seq_length=max_seq_length,
        load_in_4bit=True,
        dtype=None,
    )

    # add new tokens
    if args.add_new_tokens:
        add_new_tokens(
            model,
            tokenizer,
            new_tokens=list(SACCADE_TYPES_TOKENS.values()),
        )

    collator = DataCollatorForCompletionOnlyLM(RESPONE_TEMPLATE, tokenizer=tokenizer)

    # LoRA
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=16,
        # lora_dropout=0,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "up_proj",
            "down_proj",
            "o_proj",
            "gate_proj",
        ],
        use_rslora=True,
        use_gradient_checkpointing="unsloth",
    )

    print(f"#### Output directory: {args.output_dir}")

    model = model.to(torch.device("cuda"))

    tokenizer = get_chat_template(
        tokenizer,
        mapping={
            "role": "from",
            "content": "value",
            "user": "human",
            "assistant": "gpt",
        },
        chat_template="chatml",
    )

    def apply_template(examples):
        messages = examples["conversations"]
        text = [
            tokenizer.apply_chat_template(
                message, tokenize=False, add_generation_prompt=False
            )
            for message in messages
        ]
        return {"text": text}

    train_dataset = Dataset.from_dict(train_df)
    val_dataset = Dataset.from_dict(val_dfs["all"])

    train_dataset = train_dataset.map(apply_template, batched=True)
    val_dataset = val_dataset.map(apply_template, batched=True)
    # dataset = load_dataset("mlabonne/FineTome-100k", split="train")
    # dataset = dataset.map(apply_template, batched=True)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collator,
        args=SFTConfig(
            learning_rate=args.learning_rate,
            lr_scheduler_type=args.lr_scheduler_type,
            per_device_train_batch_size=args.per_device_train_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_step,
            num_train_epochs=args.num_train_epochs,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            logging_steps=args.logging_steps,
            optim=args.optim,
            weight_decay=args.weight_decay,
            warmup_steps=args.warmup_steps,
            output_dir=checkpoints_dir_path,
            seed=args.seed,
            # full_determinism=True,
            no_cuda=False,
            dataloader_num_workers=2,
        ),
    )

    if args.do_train:
        logger.info(f"Training, fold {fold_idx}")
        trainer.train()
    else:
        logger.info(f"Skipping training, fold {fold_idx}")

    logger.info(f"Evaluating, fold {fold_idx}")
    test_dfs = eval_model(
        trainer.model, train_df, val_dfs, test_dfs, tokenizer, custom_args=args
    )

    # for regime_name, df in val_dfs.items():
    #     for idx, row in df.iterrows():
    #         classification_probs = eval(row["classification"])
    #         predicted_class = np.argmax(classification_probs)

    #         predictions["generated_text"].append(row["generated_text"])
    #         predictions["subjects"].append(row["participant_id"])
    #         predictions["items"].append(row["unique_paragraph_id"])
    #         predictions["condition"].append("NRH")
    #         predictions["binary_label"].append(predicted_class)
    #         predictions["binary_prediction_prob"].append(
    #             classification_probs[predicted_class]
    #         )  # prob of the predicted class
    #         predictions["label"].append(row["classification_label"])
    #         predictions["prediction_prob"].append(str(classification_probs))
    #         predictions["eval_regime"].append(regime_name)
    #         predictions["eval_type"].append("val")
    #         predictions["fold_index"].append(fold_idx)
    #         predictions["ia_query"].append(
    #             "practice_trial == False & repeated_reading_trial == False & question_preview == True"
    #         )
    #         predictions["binary_prediction"].append(predicted_class)
    #         predictions["is_correct"].append(
    #             int(predicted_class == row["classification_label"])
    #         )
    #         predictions["level"].append("NRH")
    #         predictions["lonely_question"].append(row["lonely_question"])
    #         predictions["couple_question_1"].append(row["couple_question_1"])
    #         predictions["couple_question_2"].append(row["couple_question_2"])

    for regime_name, df in test_dfs.items():
        for idx, row in df.iterrows():
            classification_probs = eval(row["classification"])
            predicted_class = np.argmax(classification_probs)

            predictions["generated_text"].append(row["generated_text"])
            predictions["subjects"].append(row["participant_id"])
            predictions["items"].append(row["unique_paragraph_id"])
            predictions["condition"].append("NRH")
            predictions["binary_label"].append(predicted_class)
            predictions["binary_prediction_prob"].append(
                classification_probs[predicted_class]
            )
            predictions["label"].append(row["classification_label"])
            predictions["prediction_prob"].append(str(classification_probs))
            predictions["eval_regime"].append(regime_name)
            predictions["eval_type"].append("test")
            predictions["fold_index"].append(fold_idx)
            predictions["ia_query"].append(
                "practice_trial == False & repeated_reading_trial == False & question_preview == True"
            )
            predictions["binary_prediction"].append(predicted_class)
            predictions["is_correct"].append(
                int(predicted_class == row["classification_label"])
            )
            predictions["level"].append("NRH")
            predictions["lonely_question"].append(row["lonely_question"])
            predictions["couple_question_1"].append(row["couple_question_1"])
            predictions["couple_question_2"].append(row["couple_question_2"])

    predictions_df = pd.DataFrame(predictions)

    predictions_df.to_csv(
        f"{args.output_dir}/predictions_fold-{fold_idx}.csv",
        index=False,
    )

    def convert_paths_to_str(d):
        return {k: str(v) if isinstance(v, Path) else v for k, v in d.items()}

    # saving the configuration (args)
    config_path = Path(args.output_dir) / "training_and_testing_config.json"
    with open(config_path, "w") as f:
        json.dump(convert_paths_to_str(args.as_dict()), f, indent=4)


if __name__ == "__main__":
    main()
