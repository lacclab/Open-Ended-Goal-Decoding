#!/usr/bin/env python3
"""
Build the benchmark results LaTeX table from aggregated mixed-effects CSV outputs,
AUTO-BOLDING the highest performance in each metric × evaluation regime,
and adding significance markers:

- superscript '*', '**', '***' for significant drops vs best model
- subscript '+', '++', '+++' for significant gains vs paired baseline

Expected statistical_results CSV schema:
- columns include: ['eval_regime','accuracy','ci','question_type','type','formatted']

Expected comparisons CSV schema:
- columns include: ['term','coef','p_value','reference_model','eval_regime','type']

Usage
-----
python results_to_latex_benchmark.py \
    --results-csv /path/to/statistical_results.csv \
    --comparisons-csv /path/to/comparisons.csv \
    --out /path/to/output/gen_results_benchmark_table_bold.tex
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

# Question types mapping to keys and display names
QUESTION_TYPES = [
    ("distractor_diff", "Incorrect Human (different critical span)", False),
    ("distractor_same", "Incorrect Human (same critical span)", True),
    ("arbitrary", "Text-only Llama 3.1", False),
    ("f1_generated", "DalEye-Llama", True),
    ("GPT_only_text_generated", "Text-only GPT-4o-mini", False),
    ("4o_generated", "DalEye-GPT", True),
    ("Gemini_arbitrary_generated", "Arbitrary Gemini 3", False),
    ("Gemini_zero_shot_generated", "Gemini zero-shot", False),
    ("Gemini_few_shot_generated", "Gemini few-shot", True),
    ("LLaVA_text_only_generated", "Text-only LLaVA OneVision", False),
    ("LLaVA_generated", "DalEye-LLaVA", False),
]

# (eval_regime code, column label)
REGIME_ORDER: List[Tuple[str, str]] = [
    ("new_subject", "New Participant"),
    ("new_item", "New Item"),
    ("new_item_and_subject", "New Participant \\& Item"),
]

# (section title, df 'type' key)
SECTIONS: List[Tuple[str, str]] = [
    ("Question Word accuracy", "wh"),
    ("Question Category accuracy", "uiuc"),
    ("BLEU", "bleu"),
    ("BERTScore", "bert"),
    ("QA accuracy", "qa_accuracy"),
]

# (non-baseline model, baseline model)
BASELINE_PAIRS: List[Tuple[str, str]] = [
    ("4o_generated", "GPT_only_text_generated"),
    ("LLaVA_generated", "LLaVA_text_only_generated"),
    ("f1_generated", "arbitrary"),
    ("Gemini_few_shot_generated", "Gemini_arbitrary_generated"),
    ("Gemini_zero_shot_generated", "Gemini_arbitrary_generated"),
]


def load_results_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    df = pd.read_csv(path)
    required = {"eval_regime", "accuracy", "ci", "question_type", "type", "formatted"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    return df


def load_comparisons_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    df = pd.read_csv(path)
    required = {"term", "coef", "p_value", "reference_model", "eval_regime", "type"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    return df


def get_row(results_df: pd.DataFrame, file_key: str, metric: str, regime: str):
    """Get a specific row from the aggregated results dataframe."""
    sub = results_df[
        (results_df["question_type"] == file_key)
        & (results_df["type"] == metric)
        & (results_df["eval_regime"] == regime)
    ]
    if sub.empty:
        return None
    r = sub.iloc[0]
    return {"formatted": str(r["formatted"]), "accuracy": float(r["accuracy"])}


def p_to_marker(p_value: float, symbols: str) -> str:
    if p_value < 0.001:
        return symbols * 3
    if p_value < 0.01:
        return symbols * 2
    if p_value < 0.05:
        return symbols
    return ""


def build_comparison_lookup(
    comparisons_df: pd.DataFrame,
) -> Dict[Tuple[str, str, str, str], Tuple[float, float]]:
    lookup: Dict[Tuple[str, str, str, str], Tuple[float, float]] = {}
    for _, row in comparisons_df.iterrows():
        key = (
            str(row["reference_model"]),
            str(row["term"]),
            str(row["type"]),
            str(row["eval_regime"]),
        )
        lookup[key] = (float(row["coef"]), float(row["p_value"]))
    return lookup


def format_cell(fmt: str, is_bold: bool, star_marker: str, plus_marker: str) -> str:
    if fmt.startswith("$") and fmt.endswith("$"):
        content = fmt[1:-1]
        if is_bold:
            content = r"\mathbf{" + content + r"}"
        superscript = rf"^{{{star_marker}}}" if star_marker else ""
        subscript = rf"_{{\text{{\scriptsize {plus_marker}}}}}" if plus_marker else ""
        return "$" + content + superscript + subscript + "$"

    content = r"\mathbf{" + fmt + r"}" if is_bold else fmt
    marker = ""
    if star_marker:
        marker += rf"$^{{{star_marker}}}$"
    if plus_marker:
        marker += rf"$_{{\text{{\scriptsize {plus_marker}}}}}$"
    return content + marker


def get_significance_vs_best(
    comparisons_lookup: Dict[Tuple[str, str, str, str], Tuple[float, float]],
    best_model: str,
    model_key: str,
    metric_key: str,
    regime_code: str,
) -> str:
    if model_key == best_model:
        return ""
    comp = comparisons_lookup.get((best_model, model_key, metric_key, regime_code))
    if comp is None:
        return ""
    coef, p_value = comp
    if coef < 0:
        return p_to_marker(p_value, "*")
    return ""


def get_baseline_plus_marker(
    comparisons_lookup: Dict[Tuple[str, str, str, str], Tuple[float, float]],
    model_key: str,
    metric_key: str,
    regime_code: str,
) -> str:
    for non_baseline_model, baseline_model in BASELINE_PAIRS:
        if model_key != non_baseline_model:
            continue
        comp = comparisons_lookup.get(
            (baseline_model, non_baseline_model, metric_key, regime_code)
        )
        coef, p_value = comp
        if coef > 0:
            return p_to_marker(p_value, "+")
        return ""
    return ""


def build_table(
    results_df: pd.DataFrame,
    comparisons_df: pd.DataFrame,
    bold: bool = True,
) -> str:
    comparisons_lookup = build_comparison_lookup(comparisons_df)

    # Collect for maxima per (metric, regime)
    records = []
    for section_title, metric_key in SECTIONS:
        for regime_code, _ in REGIME_ORDER:
            for file_key, display_name, _ in QUESTION_TYPES:
                row = get_row(results_df, file_key, metric_key, regime_code)
                if row is None:
                    continue
                records.append(
                    {
                        "metric": metric_key,
                        "regime": regime_code,
                        "file_key": file_key,
                        "display_name": display_name,
                        "accuracy": row["accuracy"],
                        "formatted": row["formatted"],
                    }
                )

    # Max accuracy per (metric, regime)
    maxima: Dict[Tuple[str, str], float] = {}
    for section_title, metric_key in SECTIONS:
        for regime_code, _ in REGIME_ORDER:
            vals = [
                rec["accuracy"]
                for rec in records
                if rec["metric"] == metric_key and rec["regime"] == regime_code
            ]
            if vals:
                maxima[(metric_key, regime_code)] = max(vals)

    best_model_lookup: Dict[Tuple[str, str], Optional[str]] = {}
    for _, metric_key in SECTIONS:
        for regime_code, _ in REGIME_ORDER:
            best_model = None
            best_val = None
            for file_key, _, _ in QUESTION_TYPES:
                row = get_row(results_df, file_key, metric_key, regime_code)
                if row is None:
                    continue
                if best_val is None or row["accuracy"] > best_val:
                    best_val = row["accuracy"]
                    best_model = file_key
            best_model_lookup[(metric_key, regime_code)] = best_model

    def is_best(
        metric_key: str, regime_code: str, val: float, tol: float = 1e-12
    ) -> bool:
        m = maxima.get((metric_key, regime_code))
        if m is None:
            return False
        return val >= m - tol  # bold ties too

    lines: List[str] = []
    lines.append(r"\begin{table*}[ht!]")
    lines.append(r"\centering")
    lines.append(
        r"\caption{Presented are intercept coefficients with 95\% confidence intervals from a linear mixed effects model with random intercepts and slopes for participants and paragraphs: $trial\_score \sim 1 + (1 \mid participant) + (1 \mid paragraph) + (1\mid split)$ for eye movement models and the $item\_score \sim 1 + (1 \mid paragraph)$ for the baselines. The highest score in each combination of evaluation measure and evaluation regime is marked in bold. Significant drops compared to the best model are marked in superscript with '*' $p < 0.05$, '**' $p < 0.01$, and '***' $p < 0.001$. Significant improvements over corresponding baselines are marked in subscript with '+', '++', and '+++'.}"
    )
    lines.append(r"\small")
    lines.append(r"\resizebox{0.8\textwidth}{!}{%")
    lines.append(r"\begin{tabular}{@{}lccc@{}}")
    lines.append(r"\toprule")
    lines.append(
        r" & New Participant & New Item & \makecell{New Participant \& Item} \\"
    )
    lines.append(r"\midrule")

    for section_title, metric_key in SECTIONS:
        lines.append(r"\multicolumn{4}{l}{\textbf{" + section_title + r"}} \\")
        lines.append(r"\midrule")

        for file_key, display_name, add_midrule in QUESTION_TYPES:
            cells = []
            for regime_code, _ in REGIME_ORDER:
                row = get_row(results_df, file_key, metric_key, regime_code)
                if row is None:
                    raise ValueError(
                        f"Missing data for {file_key} in {metric_key} under {regime_code}"
                    )
                else:
                    fmt = row["formatted"]
                    best_model = best_model_lookup.get((metric_key, regime_code))
                    assert best_model is not None, (
                        f"No best model found for {metric_key} under {regime_code}"
                    )
                    star_marker = get_significance_vs_best(
                        comparisons_lookup,
                        best_model,
                        file_key,
                        metric_key,
                        regime_code,
                    )

                    plus_marker = get_baseline_plus_marker(
                        comparisons_lookup,
                        file_key,
                        metric_key,
                        regime_code,
                    )

                    cell = format_cell(
                        fmt,
                        is_bold=bold
                        and is_best(metric_key, regime_code, row["accuracy"]),
                        star_marker=star_marker,
                        plus_marker=plus_marker,
                    )
                cells.append(cell)

            lines.append(display_name + " & " + " & ".join(cells) + r" \\")
            if add_midrule:
                lines.append(r"\midrule")

        lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}%")
    lines.append(r"}")
    lines.append(r"\label{tab:gen-results}")
    lines.append(r"\end{table*}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Build benchmark LaTeX table with auto-bolding and significance markers "
            "from statistical_results.csv and comparisons.csv."
        )
    )
    ap.add_argument(
        "--results-csv",
        type=Path,
        default=Path(
            "ln_shared_data/question_decoding_generation_analysis/mixed_effects/statistical_results.csv"
        ),
        help="Path to aggregated mixed-effects summary results CSV.",
    )
    ap.add_argument(
        "--comparisons-csv",
        type=Path,
        default=Path(
            "ln_shared_data/question_decoding_generation_analysis/mixed_effects/comparisons.csv"
        ),
        help="Path to mixed-effects model comparisons CSV.",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(
            "ln_shared_data/question_decoding_generation_analysis/mixed_effects/gen_results_benchmark_table_bold.tex"
        ),
        help="Output LaTeX file path.",
    )
    args = ap.parse_args()

    results_df = load_results_csv(args.results_csv)
    comparisons_df = load_comparisons_csv(args.comparisons_csv)
    latex = build_table(results_df, comparisons_df, bold=True)
    args.out.write_text(latex, encoding="utf-8")
    print(f"Wrote LaTeX table to: {args.out}")


if __name__ == "__main__":
    main()
