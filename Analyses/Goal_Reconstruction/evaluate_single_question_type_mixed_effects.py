#!/usr/bin/env python3
"""
Script to evaluate a single question type for question reconstruction evaluation.
Based on the question_reconstruction_evaluation.ipynb notebook.

Usage:
    python evaluate_single_question_type.py --question_type f1_generated --device cuda:0
"""

import argparse
import datetime
import os

import pandas as pd
from bert_score import BERTScorer
from juliacall import Main as jl  # type: ignore
from juliacall import convert as jlconvert
from loguru import logger
from nltk.translate.bleu_score import sentence_bleu
from question_reconstruction_utils import (
    format_results,
)
from tqdm import tqdm

tqdm.pandas()

jl.seval("import Pkg")
jl.seval('Pkg.add("MixedModels")')
jl.seval('Pkg.add("DataFrames")')
jl.seval("using MixedModels")
jl.seval("using DataFrames")


def run_model(df, formula):
    """pd_to_df is a Julia function that takes a pd.DataFrame and turns it into a Julia DataFrame"""
    jl.j_df = jlconvert(jl.PyTable, df)
    jl.seval(f"j_formula = @formula({formula})")
    jl.seval("j_model = fit(MixedModel, j_formula, j_df, progress=false)")
    return jl.j_model


def load_test_data():
    """Load the test dataframe with all necessary columns."""
    try:
        test_df = pd.read_csv("outputs/test_questions_df_final_enriched_full.csv")
        logger.info(f"Loaded test data with {len(test_df)} rows")
        return test_df
    except FileNotFoundError:
        logger.error(
            "Could not find test data file. Please ensure outputs/test_questions_df_final_enriched_full.csv exists."
        )
        raise


def evaluate_question_type(question_type, device="cuda:0"):
    """
    Evaluate a single question type across all metrics and regimes.

    Args:
        question_type (str): The question type to evaluate
        device (str): CUDA device to use for BERT score computation

    Returns:
        list: List of result dictionaries
    """
    # Load test data
    df = load_test_data()

    # Setup logging
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    log_file = f"logs/{timestamp}/{question_type}.log"
    logger.add(log_file)

    # Setup BERT score wrapper
    scorer = BERTScorer(
        # lang="en",
        # rescale_with_baseline=True,
        device=device,
        batch_size=256,
        nthreads=8,
        model_type="microsoft/deberta-large-mnli",
    )

    def bert_score_wrapper(y_true, y_pred, scorer):
        P, R, F1 = scorer.score(y_pred.tolist(), y_true.tolist())
        return F1

    def bert_score_wrapper_wrapper(y_true, y_pred):
        return bert_score_wrapper(y_true, y_pred, scorer=scorer)

    results = []

    logger.info(f"Starting evaluation for question_type: {question_type}")

    # Special handling for distractor_same
    if question_type == "distractor_same":
        df = df[df["label"] != 0].copy()
        logger.info(f"Filtered data for distractor_same: {len(df)} rows remaining")

    measures = {
        "wh": {
            "pred_col": f"{question_type}_type_formatted",
            "true_col": "true_type_formatted",
            "query": None,
            "metric": "is_equal",
        },
        "uiuc": {
            "pred_col": f"{question_type}_question_UIUCCategory",
            "true_col": "true_question_UIUCCategory",
            "query": None,
            "metric": "is_equal",
        },
        "bleu": {
            "pred_col": f"{question_type}_question",
            "true_col": "true_question",
            "query": None,
            "metric": "bleu",
        },
        "bert": {
            "pred_col": f"{question_type}_question",
            "true_col": "true_question",
            "query": None,
        },
        "qa_accuracy": {
            "pred_col": f"rc_abcd_{question_type}_question",
            "true_col": "abcd_label",
            "query": "rc_is_correct_true_question == True",
            "metric": "is_equal",
        },
    }
    # Process each evaluation regime
    for regime in tqdm(
        df["eval_regime"].unique(), desc=f"Processing regimes for {question_type}"
    ):
        regime_df = df[df["eval_regime"] == regime].copy()
        logger.info(f"Processing regime: {regime} with {len(regime_df)} samples")

        for measure_name, measure_dict in measures.items():
            pred_col = measure_dict["pred_col"]
            true_col = measure_dict["true_col"]
            query = measure_dict["query"]
            if measure_name in ["qa_accuracy", "wh", "uiuc"]:
                regime_df[f"output_{measure_name}"] = regime_df.apply(
                    lambda row: row[pred_col] == row[true_col], axis=1
                )
            elif measure_name == "bleu":
                regime_df[f"output_{measure_name}"] = regime_df.apply(
                    lambda row: sentence_bleu([str(row[true_col])], str(row[pred_col])),
                    axis=1,
                )
            elif measure_name == "bert":
                regime_df[f"output_{measure_name}"] = bert_score_wrapper_wrapper(
                    regime_df[true_col], regime_df[pred_col]
                )
            else:
                raise ValueError(f"Unknown measure: {measure_name}")

            formula = f"output_{measure_name} ~ 1 + (1|participant_id) + (1|unique_paragraph_id) + (1|fold_index)"
            if query is not None:
                model_df = regime_df.query(query)
            else:
                model_df = regime_df.copy()

            metadata_coeffs = run_model(model_df, formula)

            coeffs_df = {
                "mean": model_df[f"output_{measure_name}"].mean(),
                "accuracy": metadata_coeffs.beta[0],
                "ci": metadata_coeffs.stderror[0],
                "question_type": question_type,
                "type": measure_name,
                "eval_regime": regime,
                "formula": formula,
                "query": query,
            }
            results.append(coeffs_df)

    logger.info(
        f"Completed evaluation for {question_type}. Generated {len(results)} results."
    )
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a single question type for question reconstruction"
    )
    parser.add_argument(
        "--question_type",
        type=str,
        required=True,
        choices=[
            "f1_generated",
            "w1_generated",
            "b1_generated",
            "f2_generated",
            "w2_generated",
            "b2_generated",
            "arbitrary",
            "distractor_diff",
            "distractor_same",
            "gpt_generated",
            "4o_generated",
            "Gemini_zero_shot_generated",
            "Gemini_few_shot_generated",
            "Gemini_arbitrary_generated",
            "LLaVA_generated",
            "GPT_only_text_generated",
        ],
        help="Question type to evaluate",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="CUDA device to use for BERT score computation (default: cuda:0)",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs",
        help="Directory to save results (default: outputs)",
    )

    args = parser.parse_args()

    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    # Generate timestamp for filename
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    output_subdir = os.path.join(
        args.output_dir,
        "question_reconstruction_evaluation",
        f"{timestamp}_mixed_effects",
    )
    os.makedirs(output_subdir, exist_ok=True)
    output_file = os.path.join(output_subdir, f"{args.question_type}.csv")
    logger.info(args)
    # Run evaluation
    results = evaluate_question_type(
        question_type=args.question_type,
        device=args.device,
    )

    # Format and save results
    results_df = format_results(results)

    results_df.to_csv(output_file, index=False)

    print(f"Results saved to: {output_file}")
    print("Results summary:")
    print(results_df)

    # Log final summary
    logger.info(f"Evaluation completed. Results saved to {output_file}")


if __name__ == "__main__":
    main()
