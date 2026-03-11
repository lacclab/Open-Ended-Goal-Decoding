#!/usr/bin/env python3
"""
Script to evaluate question reconstruction with two-stage pipeline:
1. Compute output columns (metrics) for all question types
2. Run mixed effects statistical tests on computed metrics

Based on the question_reconstruction_evaluation.ipynb notebook.
"""

import math
import os

import numpy as np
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
jl.seval("using StatsModels")


models = [
    "LLaVA_generated",
    "f1_generated",
    "4o_generated",
    "Gemini_zero_shot_generated",
    "Gemini_few_shot_generated",
]
baselines = [
    "LLaVA_text_only_generated",
    "distractor_diff",
    "distractor_same",
    "arbitrary",
    "Gemini_arbitrary_generated",
    "GPT_only_text_generated",
]

measure_names = ["wh", "uiuc", "bleu", "bert", "qa_accuracy"]


def run_model(df, formula, reference_model=None):
    """Fit a mixed effects model using Julia MixedModels"""
    jl.j_df = jlconvert(jl.PyTable, df)
    jl.seval(f"j_formula = @formula({formula})")
    if reference_model is not None and "model" in df.columns:
        jl.reference_model = reference_model
        jl.seval(
            "j_model = fit(MixedModel, j_formula, j_df, contrasts=Dict(:model => DummyCoding(base=reference_model)), progress=false)"
        )
    else:
        jl.seval("j_model = fit(MixedModel, j_formula, j_df, progress=false)")
    return jl.j_model


def extract_fixed_effects_table(j_model):
    """Extract fixed-effects coefficients table from a fitted Julia MixedModel."""
    jl.j_model = j_model
    coef_names = list(jl.seval("collect(String.(coefnames(j_model)))"))
    coefficients = np.array(jl.seval("collect(coef(j_model))"), dtype=float)
    std_errors = np.array(jl.seval("collect(stderror(j_model))"), dtype=float)
    z_values = coefficients / std_errors
    p_values = np.array(
        [math.erfc(abs(z) / math.sqrt(2.0)) for z in z_values], dtype=float
    )

    coef_names = [name.replace("model: ", "") for name in coef_names]

    return pd.DataFrame(
        {
            "term": coef_names,
            "coef": coefficients,
            "std_error": std_errors,
            "z": z_values,
            "p_value": p_values,
        }
    )


def compute_columns(
    device="cuda:0",
    output_subdir="ln_shared_data/question_decoding_generation_analysis/mixed_effects",
):
    """
    Compute all output columns (metrics) for all question types and save to CSV.

    Args:
        device (str): CUDA device for BERT score computation
        output_subdir (str): Directory to save preprocessed data

    Returns:
        str: Path to saved preprocessed CSV
    """
    os.makedirs(output_subdir, exist_ok=True)

    # Load base data
    df = pd.read_csv(
        "notebooks/question-decoding/outputs/test_questions_df_final_enriched_full.csv"
    )
    logger.info(f"Loaded base data with {len(df)} samples")

    # Setup BERT scorer
    scorer = BERTScorer(
        device=device,
        batch_size=256,
        nthreads=8,
        model_type="microsoft/deberta-large-mnli",
    )

    def bert_score_wrapper(y_true, y_pred):
        P, R, F1 = scorer.score(y_pred.tolist(), y_true.tolist())
        return F1

    measures = {
        "wh": {
            "pred_col": "{question_type}_type_formatted",
            "true_col": "true_type_formatted",
            "metric": "is_equal",
        },
        "uiuc": {
            "pred_col": "{question_type}_question_UIUCCategory",
            "true_col": "true_question_UIUCCategory",
            "metric": "is_equal",
        },
        "bleu": {
            "pred_col": "{question_type}_question",
            "true_col": "true_question",
            "metric": "bleu",
        },
        "bert": {
            "pred_col": "{question_type}_question",
            "true_col": "true_question",
            "metric": "bert",
        },
        "qa_accuracy": {
            "pred_col": "rc_abcd_{question_type}_question",
            "true_col": "abcd_label",
            "metric": "is_equal",
        },
    }

    all_model_dfs = []

    for model in tqdm(models + baselines, desc="Computing columns for question types"):
        model_df = df.copy()
        model_df["model"] = model
        for measure_name, measure_dict in measures.items():
            pred_col = measure_dict["pred_col"].format(question_type=model)
            true_col = measure_dict["true_col"]
            metric = measure_dict["metric"]
            assert pred_col in model_df.columns, (
                f"Predicted column {pred_col} not found for model {model}"
            )
            logger.info(f"Computing {measure_name} for {model}")

            if metric == "is_equal":
                model_df[measure_name] = model_df.apply(
                    lambda row: row[pred_col] == row[true_col], axis=1
                )
            elif metric == "bleu":
                model_df[measure_name] = model_df.apply(
                    lambda row: sentence_bleu([str(row[true_col])], str(row[pred_col])),  # type: ignore
                    axis=1,  # type: ignore
                )
            elif metric == "bert":
                model_df[measure_name] = bert_score_wrapper(
                    model_df[true_col], model_df[pred_col]
                )
            else:
                raise ValueError(f"Unknown metric: {metric}")

        model_df = model_df[
            [
                "participant_id",
                "unique_paragraph_id",
                "fold_index",
                "label",
                "eval_regime",
                "rc_is_correct_true_question",
                "model",
            ]
            + list(measures.keys())
        ]
        all_model_dfs.append(model_df)

    # Concatenate all model dataframes
    results_df = pd.concat(all_model_dfs, ignore_index=True)

    # Save preprocessed data
    output_file = os.path.join(
        output_subdir, "preprocessed_generations_for_statistical_tests.csv"
    )
    results_df.to_csv(output_file, index=False)
    logger.info(f"Saved preprocessed columns to: {output_file}")
    logger.info(
        f"Long format data shape: {results_df.shape} ({len(df)} original rows × {len(models + baselines)} models)"
    )


def run_statistical_tests(
    preprocessed_csv,
    output_subdir="ln_shared_data/question_decoding_generation_analysis/mixed_effects",
):
    """
    Run mixed effects statistical tests on preprocessed columns.

    Args:
        preprocessed_csv (str): Path to preprocessed CSV with computed columns
        output_subdir (str): Directory to save results

    Returns:
        pd.DataFrame: Results dataframe
    """
    os.makedirs(output_subdir, exist_ok=True)

    df = pd.read_csv(preprocessed_csv)
    logger.info(f"Loaded preprocessed data from: {preprocessed_csv}")

    # Collect all results
    all_results = []
    all_comparison_results = []
    regimes_to_process = ["new_item", "new_subject", "new_item_and_subject"]

    for current_regime in tqdm(regimes_to_process, desc="Processing regimes"):
        regime_df = df[df["eval_regime"] == current_regime].copy()
        logger.info(
            f"Processing regime: {current_regime} with {len(regime_df)} samples"
        )

        for measure_name in measure_names:
            do_individual = True
            if do_individual:
                for model in models + baselines:
                    # Filter for current model in long format
                    model_df = regime_df[regime_df["model"] == model].copy()

                    if measure_name not in model_df.columns:
                        raise ValueError(
                            f"Column {measure_name} not found in dataframe for question type {model}"
                        )

                    if measure_name == "qa_accuracy":
                        query = "rc_is_correct_true_question == True"
                        model_df = model_df.query(query).copy()
                    else:
                        query = None

                    if model == "distractor_same":
                        model_df = model_df[model_df["label"] != 0].copy()
                        model_df = model_df.drop_duplicates(
                            subset=["unique_paragraph_id", "label"]
                        ).copy()

                    if len(model_df) == 0:
                        raise ValueError(
                            f"No data left after applying query for {measure_name} in regime {current_regime} and model {model}"
                        )

                    if model in baselines:
                        formula = f"{measure_name} ~ 1 + (1|unique_paragraph_id)"
                    else:
                        formula = f"{measure_name} ~ 1 + (1|participant_id) + (1|unique_paragraph_id)"
                    logger.info(f"Fitting model: {formula} for {model}")

                    metadata_coeffs = run_model(
                        model_df[
                            [
                                measure_name,
                                "participant_id",
                                "unique_paragraph_id",
                                "fold_index",
                            ]
                        ],
                        formula,
                    )

                    result = {
                        "abs_diff": np.abs(
                            metadata_coeffs.beta[0] - model_df[measure_name].mean()
                        ),
                        "mean": model_df[measure_name].mean(),
                        "accuracy": metadata_coeffs.beta[0],
                        "ci": metadata_coeffs.stderror[0],
                        "question_type": model,
                        "type": measure_name,
                        "eval_regime": current_regime,
                        "formula": formula,
                        "query": query,
                        "num_samples": len(model_df),
                    }
                    all_results.append(result)

            do_all = True
            if do_all:
                for reference_model in models + baselines:
                    measure_df = regime_df.copy()

                    if measure_name == "qa_accuracy":
                        query = "rc_is_correct_true_question == True"
                        measure_df = measure_df.query(query).copy()
                    else:
                        query = None

                    measure_df = measure_df[
                        (
                            (measure_df["label"] != 0)
                            & (measure_df["model"] == "distractor_same")
                        )
                        | (measure_df["model"] != "distractor_same")
                    ].copy()

                    formula = f"{measure_name} ~ model + (1|participant_id) + (1|unique_paragraph_id)"

                    metadata_coeffs = run_model(
                        measure_df[
                            [
                                measure_name,
                                "participant_id",
                                "unique_paragraph_id",
                                "fold_index",
                                "model",
                            ]
                        ],
                        formula,
                        reference_model=reference_model,
                    )
                    print(metadata_coeffs)

                    coefficients_df = extract_fixed_effects_table(metadata_coeffs)
                    coefficients_df["reference_model"] = reference_model
                    coefficients_df["eval_regime"] = current_regime
                    coefficients_df["type"] = measure_name
                    coefficients_df["formula"] = formula
                    coefficients_df["query"] = query
                    coefficients_df["num_samples"] = len(measure_df)
                    all_comparison_results.append(coefficients_df)

    coefficients_output_file = os.path.join(
        output_subdir,
        "comparisons.csv",
    )
    all_comparison_results_df = pd.concat(all_comparison_results, ignore_index=True)
    all_comparison_results_df.to_csv(coefficients_output_file, index=False)
    logger.info(f"Saved coefficients to: {coefficients_output_file}")

    results_df = format_results(all_results)
    output_file = os.path.join(output_subdir, "statistical_results.csv")

    results_df.to_csv(output_file, index=False)
    logger.info(f"Saved statistical results to: {output_file}")
    print(f"Results saved to: {output_file}")


def main():
    """
    Main orchestrator: run either compute_columns, run_statistical_tests, or both.
    """
    # Configuration
    device = "cuda:2"

    # Preprocessing output directory
    preprocessing_dir = (
        "ln_shared_data/question_decoding_generation_analysis/mixed_effects"
    )
    os.makedirs(preprocessing_dir, exist_ok=True)

    # compute_columns(device=device, output_subdir=preprocessing_dir)
    preprocessed_csv = os.path.join(
        preprocessing_dir, "preprocessed_generations_for_statistical_tests.csv"
    )
    run_statistical_tests(preprocessed_csv=preprocessed_csv)


if __name__ == "__main__":
    main()
