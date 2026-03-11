#!/usr/bin/env python3
"""
Build the DalEye-Llama results LaTeX table from six generated CSVs,
AUTO-BOLDING the highest performance in each metric × evaluation regime.

Expected CSV schema:
- columns: ['eval_regime','accuracy','ci','question_type','type','formatted']
- 'type' values used: 'wh', 'uiuc', 'bleu', 'bert', 'qa_accuracy'
- 'eval_regime' values used: 'new_subject', 'new_item', 'new_item_and_subject'
- 'formatted' contains a LaTeX-ready value like: $65.100 \\pm 0.800$

Usage
-----
python results_to_latex.py \
    --results-csv /mnt/data/statistical_results.csv \
  --out /mnt/data/gen_results_variations_table_bold.tex
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

PROMPTS = ["Task prompt \\#1", "Task prompt \\#2"]
REPS = ["Fixation-level", "Word-level", "Both fixation- and word-level"]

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

QUESTION_TYPE_BY_PROMPT_REP: Dict[Tuple[str, str], str] = {
    ("Task prompt \\#1", "Fixation-level"): "f1_generated",
    ("Task prompt \\#1", "Word-level"): "w1_generated",
    ("Task prompt \\#1", "Both fixation- and word-level"): "b1_generated",
    ("Task prompt \\#2", "Fixation-level"): "f2_generated",
    ("Task prompt \\#2", "Word-level"): "w2_generated",
    ("Task prompt \\#2", "Both fixation- and word-level"): "b2_generated",
}


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    df = pd.read_csv(path)
    required = {"eval_regime", "accuracy", "ci", "question_type", "type", "formatted"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    return df


def get_row(
    results_df: pd.DataFrame,
    prompt: str,
    rep: str,
    metric: str,
    regime: str,
):
    question_type = QUESTION_TYPE_BY_PROMPT_REP.get((prompt, rep))
    if question_type is None:
        return None
    sub = results_df[
        (results_df["question_type"] == question_type)
        & (results_df["type"] == metric)
        & (results_df["eval_regime"] == regime)
    ]
    if sub.empty:
        return None
    r = sub.iloc[0]
    return {"formatted": str(r["formatted"]), "accuracy": float(r["accuracy"])}


def build_table(results_df: pd.DataFrame, bold: bool = True) -> str:
    # Collect for maxima per (metric, regime)
    records = []
    for section_title, metric_key in SECTIONS:
        for regime_code, _ in REGIME_ORDER:
            for prompt in PROMPTS:
                for rep in REPS:
                    row = get_row(results_df, prompt, rep, metric_key, regime_code)
                    if row is None:
                        continue
                    records.append(
                        {
                            "metric": metric_key,
                            "regime": regime_code,
                            "prompt": prompt,
                            "rep": rep,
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
        r"\caption{Test evaluations of the DalEye-Llama model benchmarked against the word-level and combined word- and fixation-level input representations, and for the task prompt variation.}"
    )
    lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(r"\begin{tabular}{@{}llccc@{}}")
    lines.append(r"\toprule")
    lines.append(
        r" & & New Participant & New Item & \makecell{New Participant \& Item} \\"
    )
    lines.append(r"\midrule")

    for section_title, metric_key in SECTIONS:
        lines.append(r"\multicolumn{5}{l}{\textbf{" + section_title + r"}} \\")
        lines.append(r"\midrule")
        for prompt in PROMPTS:
            lines.append(r"\multirow{3}{*}{" + prompt + r"} ")
            for rep in REPS:
                cells = []
                for regime_code, _ in REGIME_ORDER:
                    row = get_row(results_df, prompt, rep, metric_key, regime_code)
                    if row is None:
                        cell = r"--"
                    else:
                        fmt = row["formatted"]

                        if bold and is_best(metric_key, regime_code, row["accuracy"]):
                            # Extract content from within $ delimiters and apply bold
                            if fmt.startswith("$") and fmt.endswith("$"):
                                content = fmt[1:-1]  # Remove $ delimiters
                                cell = r"$\mathbf{" + content + r"}$"
                            else:
                                cell = r"\mathbf{" + fmt + r"}"
                        else:
                            cell = fmt
                    cells.append(cell)
                lines.append("  & " + rep + "  & " + " & ".join(cells) + r" \\")
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}%")
    lines.append(r"}")
    lines.append(r"\label{tab:gen-results-variations}")
    lines.append(r"\end{table*}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(
        description="Build DalEye-Llama LaTeX table with auto-bolding of best values."
    )
    ap.add_argument(
        "--results-csv",
        type=Path,
        default=Path(
            "ln_shared_data/question_decoding_generation_analysis/mixed_effects/statistical_results_variations.csv"
        ),
        help="Path to aggregated mixed-effects summary results CSV.",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(
            "ln_shared_data/question_decoding_generation_analysis/mixed_effects/gen_results_variations_table.tex"
        ),
        help="Output LaTeX file path.",
    )
    args = ap.parse_args()

    results_df = load_csv(args.results_csv)
    latex = build_table(results_df, bold=True)
    args.out.write_text(latex, encoding="utf-8")
    print(f"Wrote LaTeX table to: {args.out}")


if __name__ == "__main__":
    main()
