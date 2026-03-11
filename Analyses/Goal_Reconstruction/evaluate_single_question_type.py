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

import numpy as np
import pandas as pd
from bert_score import BERTScorer
from loguru import logger
from question_reconstruction_utils import (
    bert_score_wrapper,
    bleu_wrapper,
    evaluate_bootstrap,
    format_results,
)
from sklearn.metrics import accuracy_score, cohen_kappa_score
from tqdm import tqdm
from loguru import logger
import datetime
tqdm.pandas()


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


def evaluate_question_type(question_type, device="cuda:0", n_bootstrap=1000):
    """
    Evaluate a single question type across all metrics and regimes.

    Args:
        question_type (str): The question type to evaluate
        device (str): CUDA device to use for BERT score computation
        n_bootstrap (int): Number of bootstrap samples for confidence intervals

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

    def bert_score_wrapper_wrapper(y_true, y_pred):
        return bert_score_wrapper(y_true, y_pred, scorer=scorer)

    results = []

    logger.info(f"Starting evaluation for question_type: {question_type}")

    # Special handling for distractor_same
    if question_type == "distractor_same":
        df = df[df["label"] != 0].copy()
        logger.info(f"Filtered data for distractor_same: {len(df)} rows remaining")

    # Process each evaluation regime
    for regime in tqdm(
        df["eval_regime"].unique(), desc=f"Processing regimes for {question_type}"
    ):
        regime_df = df[df["eval_regime"] == regime].copy()
        logger.info(f"Processing regime: {regime} with {len(regime_df)} samples")

        # QA Accuracy
        try:
            logger.info(f"{question_type=}, {regime=}, QA Accuracy")
            correct_answers_df = regime_df.query("rc_is_correct_true_question == True")
            if len(correct_answers_df) == 0:
                logger.warning(
                    f"No correct answers found for {regime}, {question_type}"
                )
                raise ValueError("No correct answers available")

            acc = evaluate_bootstrap(
                metric_func=accuracy_score,
                y_pred=correct_answers_df[f"rc_abcd_{question_type}_question"],
                y_true=correct_answers_df["abcd_label"],
                eval_regime=regime,
                question_type=question_type,
                measure_type="qa_accuracy",
                n_bootstrap=n_bootstrap,
            )
        except Exception as e:
            logger.error(
                f"Skipping QA Accuracy {regime}, {question_type} due to error: {e}"
            )
            acc = {
                "eval_regime": regime,
                "accuracy": np.nan,
                "ci": np.nan,
                "question_type": question_type,
                "type": "qa_accuracy",
            }

        # WH-type Cohen's Kappa
        try:
            logger.info(f"{question_type=}, {regime=}, WH-type")
            wh_type = evaluate_bootstrap(
                metric_func=cohen_kappa_score,
                y_pred=regime_df[f"{question_type}_type_formatted"],
                y_true=regime_df["true_type_formatted"],
                eval_regime=regime,
                question_type=question_type,
                measure_type="wh",
                n_bootstrap=n_bootstrap,
            )
        except Exception as e:
            logger.error(
                f"Skipping WH-type {regime}, {question_type} due to error: {e}"
            )
            wh_type = {
                "eval_regime": regime,
                "accuracy": np.nan,
                "ci": np.nan,
                "question_type": question_type,
                "type": "wh",
            }

        # BLEU scores
        try:
            logger.info(f"{question_type=}, {regime=}, BLEU")
            bleu = evaluate_bootstrap(
                metric_func=bleu_wrapper,
                y_pred=regime_df[f"{question_type}_question"].tolist(),
                y_true=regime_df["true_question"].tolist(),
                eval_regime=regime,
                question_type=question_type,
                measure_type="bleu",
                n_bootstrap=n_bootstrap,
            )
        except Exception as e:
            logger.error(f"Skipping BLEU {regime}, {question_type} due to error: {e}")
            bleu = {
                "eval_regime": regime,
                "accuracy": np.nan,
                "ci": np.nan,
                "question_type": question_type,
                "type": "bleu",
            }

        # UIUC-type Cohen's Kappa
        try:
            logger.info(f"{question_type=}, {regime=}, UIUC")
            uiuc = evaluate_bootstrap(
                metric_func=cohen_kappa_score,
                y_pred=regime_df[f"{question_type}_question_UIUCCategory"],
                y_true=regime_df["true_question_UIUCCategory"],
                eval_regime=regime,
                question_type=question_type,
                measure_type="uiuc",
                n_bootstrap=n_bootstrap,
            )
        except Exception as e:
            logger.error(f"Skipping UIUC {regime}, {question_type} due to error: {e}")
            uiuc = {
                "eval_regime": regime,
                "accuracy": np.nan,
                "ci": np.nan,
                "question_type": question_type,
                "type": "uiuc",
            }

        # BERTScore
        try:
            logger.info(f"{question_type=}, {regime=}, BERT")
            bert_score = evaluate_bootstrap(
                metric_func=bert_score_wrapper_wrapper,
                y_pred=regime_df[f"{question_type}_question"],
                y_true=regime_df["true_question"],
                eval_regime=regime,
                question_type=question_type,
                measure_type="bert",
                n_bootstrap=n_bootstrap,
            )
        except Exception as e:
            logger.error(f"Skipping BERT, {regime}, {question_type} due to error: {e}")
            bert_score = {
                "eval_regime": regime,
                "accuracy": np.nan,
                "ci": np.nan,
                "question_type": question_type,
                "type": "bert",
            }

        results.extend([acc, wh_type, bleu, uiuc, bert_score])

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
        "--n_bootstrap",
        type=int,
        default=1000,
        help="Number of bootstrap samples for confidence intervals (default: 1000)",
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
        f"{timestamp}_nboot{args.n_bootstrap}",
    )
    os.makedirs(output_subdir, exist_ok=True)
    output_file = os.path.join(output_subdir, f"{args.question_type}.csv")
    logger.info(args)
    # Run evaluation
    results = evaluate_question_type(
        question_type=args.question_type,
        device=args.device,
        n_bootstrap=args.n_bootstrap,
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
