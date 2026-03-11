from pathlib import Path

import numpy as np
import pandas as pd
from question_reconstruction_utils import (
    add_question_wh_type,
    check_correct_answer,
    get_answer_by_char,
)
from tqdm import tqdm
from transformers import RobertaForMultipleChoice, RobertaTokenizer

from csd_scripts.question_prediction.add_question_categories.main import uiuc_categorize

tqdm.pandas()

device = "cuda:0"
model_name = "LIAMF-USP/roberta-large-finetuned-race"
# Load tokenizer and model
tokenizer = RobertaTokenizer.from_pretrained(model_name)
model = RobertaForMultipleChoice.from_pretrained(model_name).to(device)  # type: ignore
model.eval()

from typing import Sequence


def add_rc_scores(
    df: pd.DataFrame,
    *,
    paragraph_col: str,
    question_col: str,
    option_cols: Sequence[str] = ("answer_A", "answer_B", "answer_C", "answer_D"),
    prefix: str,
    tokenizer,
    model,
    device,
    use_progress: bool = True,
    make_abcd: bool = True,
    make_is_correct: bool = True,
) -> pd.DataFrame:
    """
    Adds:
      - rc_logits_{prefix}
      - rc_abcd_{prefix} (optional)
      - rc_is_correct_{prefix} (optional, assumes correct option is A / index 0)
    """
    apply_fn = getattr(df, "progress_apply", df.apply) if use_progress else df.apply

    logits_col = f"rc_logits_{prefix}"
    df[logits_col] = apply_fn(
        lambda x: check_correct_answer(
            paragraph=x[paragraph_col],
            question=x[question_col],
            options=[x[c] for c in option_cols],
            tokenizer=tokenizer,
            model=model,
            device=device,
        ),
        axis=1,
    )

    if make_abcd:
        df[f"rc_abcd_{prefix}"] = df.apply(
            lambda x: int(np.argmax(x[logits_col])), axis=1
        )

    if make_is_correct:
        df[f"rc_is_correct_{prefix}"] = df.apply(
            lambda x: int(np.argmax(x[logits_col])) == 0, axis=1
        )

    return df


def process_gpt(
    gpt: pd.DataFrame,
    arbitrary_df: pd.DataFrame,
    ia_Paragraph_df: pd.DataFrame,
    tokenizer,
    model,
    device,
) -> pd.DataFrame:
    gpt = gpt.rename(
        columns={"items": "unique_paragraph_id", "subjects": "participant_id"}
    ).drop(columns=["paragraph"])
    gpt = pd.merge(
        gpt,
        ia_Paragraph_df,
        on=["unique_paragraph_id", "participant_id"],
        how="inner",
        validate="m:1",
    )
    print(f"Number of NaNs in gpt: {gpt.isna().sum().sum()}")
    gpt = gpt.fillna("")

    gpt = add_rc_scores(
        gpt,
        paragraph_col="paragraph",
        question_col="gpt_generated_question",
        prefix="gpt_generated_question",
        tokenizer=tokenizer,
        model=model,
        device=device,
        make_is_correct=False,  # keep previous behavior
    )

    # keep existing argmax-based label column name
    # (already added by helper): rc_abcd_gpt_generated_question

    # carry over eval metadata from arbitrary_df (your existing hack)
    gpt["eval_regime"] = arbitrary_df["eval_regime"]
    gpt["eval_type"] = arbitrary_df["eval_type"]
    return gpt


def process_ia_paragraph(ia_Paragraph_df: pd.DataFrame) -> pd.DataFrame:
    ia_Paragraph_df["answer_A"] = ia_Paragraph_df.apply(
        lambda row: get_answer_by_char(row, "A"), axis=1
    )
    ia_Paragraph_df["answer_B"] = ia_Paragraph_df.apply(
        lambda row: get_answer_by_char(row, "B"), axis=1
    )
    ia_Paragraph_df["answer_C"] = ia_Paragraph_df.apply(
        lambda row: get_answer_by_char(row, "C"), axis=1
    )
    ia_Paragraph_df["answer_D"] = ia_Paragraph_df.apply(
        lambda row: get_answer_by_char(row, "D"), axis=1
    )
    return ia_Paragraph_df


def process_arbitrary(
    df: pd.DataFrame, ia_Paragraph_df: pd.DataFrame, tokenizer, model, device
) -> pd.DataFrame:
    df = df.rename(
        columns={"items": "unique_paragraph_id", "subjects": "participant_id"}
    )
    df = pd.merge(
        df,
        ia_Paragraph_df,
        on=["unique_paragraph_id", "participant_id"],
        how="inner",
        validate="m:1",
    )

    df = add_rc_scores(
        df,
        paragraph_col="paragraph",
        question_col="generated_question",
        prefix="arbitrary_question",
        tokenizer=tokenizer,
        model=model,
        device=device,
        make_is_correct=False,  # keep previous behavior
    )

    # Keep your output naming for the question itself
    df = df.rename(columns={"generated_question": "arbitrary_question"})
    return df


def process_main_df(
    df: pd.DataFrame,
    ia_Paragraph_df: pd.DataFrame,
    tokenizer,
    model,
    device,
) -> pd.DataFrame:
    df = pd.merge(
        df,
        ia_Paragraph_df,
        on=["unique_paragraph_id", "participant_id"],
        how="inner",
        validate="m:1",
    )

    df["generated_question"] = df["generated_text"].progress_apply(
        lambda x: x.split(
            "The reader is attempting to answer the following question: "
        )[-1]
        if isinstance(x, str)
        else ""
    )

    df = add_rc_scores(
        df,
        paragraph_col="paragraph",
        question_col="generated_question",
        prefix="generated_question",
        tokenizer=tokenizer,
        model=model,
        device=device,
        make_is_correct=False,
    )

    return df


def process_true(df: pd.DataFrame, tokenizer, model, device) -> pd.DataFrame:
    df["true_question"] = df.apply(
        lambda x: [
            x["lonely_question"],
            x["couple_question_1"],
            x["couple_question_2"],
        ][x["label"]],
        axis=1,
    )

    dedup = df.drop_duplicates(
        subset=["unique_paragraph_id", "onestopqa_question_id"]
    ).copy()

    dedup = add_rc_scores(
        dedup,
        paragraph_col="paragraph",
        question_col="true_question",
        prefix="true_question",
        tokenizer=tokenizer,
        model=model,
        device=device,
        make_is_correct=True,
    )

    df = df.merge(
        dedup[
            [
                "unique_paragraph_id",
                "onestopqa_question_id",
                "rc_logits_true_question",
                "rc_is_correct_true_question",
            ]
        ],
        on=["unique_paragraph_id", "onestopqa_question_id"],
        how="left",
    )
    return df


cfg = {
    "base_path": Path("."),
    "csv_path": Path(
        "ln_shared_data/question-decoding-data/DalEyeLlama_Scanpaths_Input/words_saccades_words_none_paragraph_feat_word_index_word_total_dwell_time_incoming_forward_saccades_incoming_backward_saccades_outgoing_forward_saccades_outgoing_backward_saccades/fold_0/predictions_fold-0.csv",
    ),
    "ia_Paragraph_csv_path": Path(
        "ln_shared_data/onestop/OneStop_v1_20250115/lacclab_processed/ia_Paragraph.csv"
    ),
    "ia_use_cols": [
        "participant_id",
        "unique_paragraph_id",
        "answer_1",
        "answer_2",
        "answer_3",
        "answer_4",
        "answers_order",
        "paragraph",
        "practice_trial",
        "repeated_reading_trial",
        "question_preview",
        "onestopqa_question_id",
    ],
}

ia_Paragraph_df = (
    pd.read_csv(
        cfg["base_path"] / cfg["ia_Paragraph_csv_path"],
        usecols=cfg["ia_use_cols"],
        engine="pyarrow",
    )
    .query("practice_trial==0 & repeated_reading_trial==0 & question_preview==1")
    .drop_duplicates(subset=["unique_paragraph_id", "participant_id"])
)
ia_Paragraph_df = process_ia_paragraph(ia_Paragraph_df)


def process_variation(model_name: str, model_path: str):
    model_df = pd.read_csv(model_path)
    model_df = model_df[
        [
            "generated_text",  # generated_question
            "subjects",  # participant_id
            "items",  # unique_paragraph_id
            "eval_regime",
            "eval_type",
            "fold_index",  # fold
        ]
    ]

    model_df = model_df.rename(
        columns={"items": "unique_paragraph_id", "subjects": "participant_id"}
    )
    model_df = process_main_df(
        df=model_df,
        ia_Paragraph_df=ia_Paragraph_df,
        tokenizer=tokenizer,
        model=model,
        device=device,
    )
    model_df = model_df.rename(
        columns={
            "generated_question": f"{model_name}_generated_question",
            "rc_logits_generated_question": f"rc_logits_{model_name}_generated_question",
            "rc_abcd_generated_question": f"rc_abcd_{model_name}_generated_question",
        }
    )
    model_dedup = (
        model_df[[f"{model_name}_generated_question"]].drop_duplicates().copy()
    )
    model_dedup = uiuc_categorize(
        model_dedup, q_colnames=[f"{model_name}_generated_question"]
    )
    model_df = model_df.merge(
        model_dedup, on=[f"{model_name}_generated_question"], how="left", validate="m:1"
    )

    def format_uiuc(column):
        return (
            column.str.replace("LOCATION", "Location")
            .str.replace("DESCRIPTION", "Description")
            .str.replace(" DESCRIPTION", "Description")
            .str.replace("DESCREASONIPTION", "Description")
            .str.replace("REASON", "Reason")
            .str.replace("HUMAN", "Human")
            .str.replace("NUMERIC", "Numeric")
            .str.replace("ENTITY", "Entity")
            .str.replace("MANNER", "Manner")
            .str.replace("DEFINITION", "Definitions")
        )

    model_df[f"{model_name}_generated_question_UIUCCategory"] = format_uiuc(
        model_df[f"{model_name}_generated_question_UIUCCategory"]
    )
    model_df = add_question_wh_type(
        df=model_df, question_types=[f"{model_name}_generated"]
    )

    model_df.to_csv(path_or_buf=f"outputs/{model_name}.csv", index=False)
    print(f"Saved outputs/{model_name}.csv")
    return model_df


import sys

process_variation(model_name=sys.argv[1], model_path=sys.argv[2])
