import numpy as np
import pandas as pd
import torch
from nltk.translate.bleu_score import corpus_bleu
from tqdm import tqdm

tqdm.pandas()
import random


##### Annotation Functions
def get_distractor_same(row):
    if row["label"] == 0:
        return ""
    elif row["label"] == 1:
        return row["couple_question_2"]
    elif row["label"] == 2:
        return row["couple_question_1"]
    else:
        raise ValueError("Invalid label")


def get_distractor_diff(row):
    if row["label"] == 0:
        return random.choice([row["couple_question_1"], row["couple_question_2"]])
    elif row["label"] == 1:
        return row["lonely_question"]
    elif row["label"] == 2:
        return row["lonely_question"]
    else:
        raise ValueError("Invalid label")


# Function to evaluate a question using RoBERTa Multiple-Choice model
def check_correct_answer(paragraph, question, options, tokenizer, model, device="cpu"):
    if pd.isna(question) or any(pd.isna(opt) for opt in options):
        raise ValueError("Question or options cannot be NaN")

    # Tokenize each answer choice with the question + paragraph
    choices_inputs = []
    for option in options:
        question_option = f"{question} {option}"
        inputs = tokenizer(
            paragraph,
            question_option,
            add_special_tokens=True,
            max_length=512,
            padding="max_length",
            truncation=False,
            return_tensors="pt",
        )
        choices_inputs.append(inputs)

    # Convert choices to model input format
    input_ids = (
        torch.cat([x["input_ids"] for x in choices_inputs], dim=0)
        .unsqueeze(0)
        .to(device)
    )  # (1, 4, seq_len)
    attention_mask = (
        torch.cat([x["attention_mask"] for x in choices_inputs], dim=0)
        .unsqueeze(0)
        .to(device)
    )  # (1, 4, seq_len)

    # Forward pass through the model
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)

    return outputs.logits.squeeze().tolist()


def extract_wh_type(series):
    wh_words = ["What", "Who", "Why", "How", "Where", "When", "Which", "Whom", "Whose"]
    wh_type = series.str.split().str[0]
    wh_type_formatted = wh_type.apply(lambda x: x if x in wh_words else "Other")
    return wh_type_formatted


def add_question_wh_type(
    df,
    question_types: list = [
        "generated",
        "arbitrary",
        "true",
        "gpt_generated",
        "distractor_same",
        "distractor_diff",
    ],
):
    for question_type in question_types:
        df[f"{question_type}_type_formatted"] = extract_wh_type(
            df[f"{question_type}_question"]
        )
    return df


def add_distractor_categories(df: pd.DataFrame, uiuc: pd.DataFrame):
    df = df.merge(
        uiuc[
            [
                "eval_regime",
                "eval_type",
                "unique_paragraph_id",
                "participant_id",
                "true_question_UIUCCategory",
            ]
        ],
        on=[
            "eval_regime",
            "eval_type",
            "unique_paragraph_id",
            "participant_id",
        ],
    )
    for i, row in df.iterrows():
        # find the true_question_UIUCCategory for the distractor by taking the same unique_paragraph_id and based on the other row
        paragraph_df = df[
            df.unique_paragraph_id == row["unique_paragraph_id"]
        ].drop_duplicates(subset=["true_question"])

        # For distractor_same_UIUCCategory
        match_df = paragraph_df[
            paragraph_df["true_question"] == row["distractor_same_question"]
        ]
        if not match_df.empty:
            df.at[i, "distractor_same_question_UIUCCategory"] = match_df[
                "true_question_UIUCCategory"
            ].values[0]
        else:
            df.at[i, "distractor_same_question_UIUCCategory"] = (
                None  # or some default value
            )

        # For distractor_diff_UIUCCategory
        match_df = paragraph_df[
            paragraph_df["true_question"] == row["distractor_diff_question"]
        ]
        if not match_df.empty:
            df.at[i, "distractor_diff_question_UIUCCategory"] = match_df[
                "true_question_UIUCCategory"
            ].values[0]
        else:
            df.at[i, "distractor_diff_question_UIUCCategory"] = (
                None  # or some default value
            )

    return df


def add_qa_res_distractors(
    df: pd.DataFrame, model, tokenizer, device="cpu"
) -> pd.DataFrame:
    df["distractor_same_question"] = df.progress_apply(
        lambda x: get_distractor_same(x), axis=1
    )  # type: ignore
    df["distractor_diff_question"] = df.progress_apply(
        lambda x: get_distractor_diff(x), axis=1
    )  # type: ignore

    deduplicated_merged_df = df.drop_duplicates(
        subset=[
            "unique_paragraph_id",
            "onestopqa_question_id",
            "distractor_same_question",
            "distractor_diff_question",
        ]
    ).copy()

    # Process all questions in one go for efficiency
    for question_type in ["distractor_same_question", "distractor_diff_question"]:
        # Calculate logits for each question type
        logits_column = f"rc_logits_{question_type}"
        deduplicated_merged_df[logits_column] = deduplicated_merged_df.progress_apply(
            lambda x: check_correct_answer(
                paragraph=x["paragraph"],
                question=x[question_type],
                options=[x["answer_A"], x["answer_B"], x["answer_C"], x["answer_D"]],
                tokenizer=tokenizer,
                model=model,
                device=device,
            ),  # type: ignore
            axis=1,
        )

        # Calculate predicted answer based on logits
        abcd_column = f"rc_abcd_{question_type}"
        deduplicated_merged_df[abcd_column] = deduplicated_merged_df.apply(
            lambda x: np.argmax(x[logits_column]),  # type: ignore
            axis=1,
        )

    merged_df = df.merge(
        deduplicated_merged_df[
            [
                "unique_paragraph_id",
                "onestopqa_question_id",
                "rc_abcd_distractor_diff_question",
                "distractor_diff_question",
                "distractor_same_question",
                "rc_abcd_distractor_same_question",
            ]
        ],
        on=["unique_paragraph_id", "onestopqa_question_id"],
        how="left",
    )

    return merged_df


def get_answer_by_char(row, char):
    answer_idx = eval(row["answers_order"]).index(char)
    return row[f"answer_{answer_idx + 1}"]


########### Evaluation functions ###########


def evaluate_bootstrap(
    metric_func,
    y_pred,
    y_true,
    eval_regime,
    question_type,
    measure_type,
    n_bootstrap=1000,
):
    mean, ci = bootstrap_ci(
        metric_func=metric_func, y_pred=y_pred, y_true=y_true, n_bootstrap=n_bootstrap
    )
    return {
        "eval_regime": eval_regime,
        "accuracy": mean,
        "ci": ci,
        "question_type": question_type,
        "type": measure_type,
    }


def bootstrap_ci(metric_func, y_true, y_pred, n_bootstrap=1000, alpha=0.05):
    """
    Computes bootstrap confidence intervals using normal approximation
    and returns the symmetrical confidence interval width.

    Args:
        metric_func (function): Metric function (e.g., accuracy_score).
        y_true (list): True labels.
        y_pred (list): Predicted labels.
        n_bootstrap (int): Number of bootstrap samples.
        alpha (float): Confidence level (default 95%).

    Returns:
        tuple: (mean_metric, ci_radius)
    """
    n = len(y_true)
    boot_metrics = []
    rng = np.random.default_rng(42)  # Fixed seed for reproducibility

    for _ in range(n_bootstrap):
        indices = rng.integers(0, n, n)
        boot_y_true = np.array(y_true)[indices]
        boot_y_pred = np.array(y_pred)[indices]
        boot_metrics.append(metric_func(boot_y_true, boot_y_pred))

    mean_metric = np.mean(boot_metrics)
    std_metric = np.std(boot_metrics, ddof=1)  # Sample standard deviation

    # Normal approximation for CI
    z = 1.96  # Approximate 95% confidence level (for normal distribution)
    ci_radius = z * std_metric  # Symmetric confidence interval radius

    return mean_metric, ci_radius


# Individual sentence bleu function for bootstrap evaluation
def bleu_wrapper(y_true, y_pred):
    return corpus_bleu(
        list_of_references=[[str(q)] for q in y_true],
        hypotheses=y_pred,
    )


def bert_score_wrapper(y_true, y_pred, scorer):
    P, R, F1 = scorer.score(y_pred.tolist(), y_true.tolist())
    return F1.mean()  # type: ignore


def assert_all_columns_exist(test_df, question_types):
    # Define required columns
    required_cols = [
        "eval_regime",
        "rc_is_correct_true_question",
        "abcd_label",
        "true_type_formatted",
        "true_question",
        "true_question_UIUCCategory",
        "label",
        "gpt_generated_question",
    ]
    # Add dynamic per-question-type columns
    for qt in question_types:
        required_cols.extend(
            [
                f"rc_abcd_{qt}_question",
                f"{qt}_type_formatted",
                f"{qt}_question",
                f"{qt}_question_UIUCCategory",
            ]
        )

    # Ensure all required columns exist
    missing = [col for col in required_cols if col not in test_df.columns]
    assert not missing, f"Missing required columns: {missing}"


def format_results(results):
    # Results
    results_df = pd.DataFrame(results)

    results_df["formatted"] = results_df.apply(
        lambda x: f"${x.get('accuracy', x.get('mean')):.3f} \\pm {x['ci']:.3f}$", axis=1
    )
    return results_df
