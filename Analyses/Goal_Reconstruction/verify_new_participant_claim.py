#!/usr/bin/env python3
"""Verify the New Participant claim from mixed-effects pairwise comparisons.

Claim to verify:
"In the New Participant evaluation, \daleyegpt, \daleyellama,
and Gemini few-shot generated questions outperform all the baseline questions
on all five metrics ($p<0.001$ in all cases)"

This script checks `comparisons.csv` rows where:
- eval_regime == "new_subject"
- type in {wh, uiuc, bleu, bert, qa_accuracy}
- reference_model is a baseline
- term is one of the three target generated models

A pair is considered supporting evidence iff:
- coef > 0 (target model > reference baseline)
- p_value < 0.001
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

TARGET_MODELS = {
    "daleyegpt": "4o_generated",
    "daleyellama": "f1_generated",
    "gemini_few_shot": "Gemini_few_shot_generated",
}

BASELINES = [
    "LLaVA_text_only_generated",
    "distractor_diff",
    "distractor_same",
    "arbitrary",
    "Gemini_arbitrary_generated",
    "GPT_only_text_generated",
]

METRICS = ["wh", "uiuc", "bleu", "bert", "qa_accuracy"]
REGIME = "new_subject"
P_THRESHOLD = 0.001


def evaluate_claim(df: pd.DataFrame) -> tuple[bool, pd.DataFrame, pd.DataFrame]:
    checks: list[dict[str, object]] = []

    for target_label, target_model in TARGET_MODELS.items():
        for baseline in BASELINES:
            for metric in METRICS:
                mask = (
                    (df["eval_regime"] == REGIME)
                    & (df["type"] == metric)
                    & (df["reference_model"] == baseline)
                    & (df["term"] == target_model)
                )

                rows = df.loc[mask, ["coef", "p_value", "num_samples"]]

                if rows.empty:
                    checks.append(
                        {
                            "target": target_label,
                            "target_model": target_model,
                            "baseline": baseline,
                            "metric": metric,
                            "status": "missing_row",
                            "coef": float("nan"),
                            "p_value": float("nan"),
                            "passes_direction": False,
                            "passes_p": False,
                            "passes": False,
                        }
                    )
                    continue

                row = rows.iloc[0]
                coef = float(row["coef"])
                p_value = float(row["p_value"])
                passes_direction = coef > 0
                passes_p = p_value < P_THRESHOLD
                passes = passes_direction and passes_p

                checks.append(
                    {
                        "target": target_label,
                        "target_model": target_model,
                        "baseline": baseline,
                        "metric": metric,
                        "status": "ok",
                        "coef": coef,
                        "p_value": p_value,
                        "passes_direction": passes_direction,
                        "passes_p": passes_p,
                        "passes": passes,
                    }
                )

    checks_df = pd.DataFrame(checks)
    failures_df = checks_df[~checks_df["passes"]].copy()
    claim_holds = failures_df.empty
    return claim_holds, checks_df, failures_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify New Participant claim from comparisons.csv"
    )
    parser.add_argument(
        "--comparisons-csv",
        type=Path,
        default=Path(
            "ln_shared_data/question_decoding_generation_analysis/mixed_effects/comparisons.csv"
        ),
        help="Path to comparisons.csv",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.comparisons_csv)
    claim_holds, checks_df, failures_df = evaluate_claim(df)

    total_checks = len(checks_df)
    passed_checks = int(checks_df["passes"].sum())

    print("=== Claim Verification: New Participant (new_subject) ===")
    print(f"Comparisons file: {args.comparisons_csv}")
    print(f"Total checks: {total_checks}")
    print(f"Passed checks: {passed_checks}")
    print(f"Failed checks: {total_checks - passed_checks}")
    print()

    if claim_holds:
        print("RESULT: TRUE")
        print(
            "All target models (daleyegpt, daleyellama, gemini_few_shot) outperform all baselines"
            f" on all five metrics with p < {P_THRESHOLD}."
        )
    else:
        print("RESULT: FALSE")
        print(
            "The claim does not hold for all target × baseline × metric combinations."
        )
        print()
        print("Failing combinations:")
        print(
            failures_df[
                [
                    "target",
                    "target_model",
                    "baseline",
                    "metric",
                    "status",
                    "coef",
                    "p_value",
                    "passes_direction",
                    "passes_p",
                ]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
