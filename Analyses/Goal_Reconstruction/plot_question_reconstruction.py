from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cycler import cycler
from matplotlib.markers import MarkerStyle
from matplotlib.offsetbox import AnnotationBbox, DrawingArea
from matplotlib.patches import PathPatch
from matplotlib.transforms import Affine2D


def plot_question_reconstruction(save_path: Path, results_df: pd.DataFrame):
    # ========== Style ==========
    plt.rcParams.update(
        {
            "text.color": (0.2, 0.2, 0.2),
            "axes.titlesize": 24,
            "axes.labelsize": 22,
            "xtick.labelsize": 22,
            "ytick.labelsize": 22,
            "axes.edgecolor": (0.1, 0.1, 0.1),
            "axes.labelcolor": (0.1, 0.1, 0.1),
            "axes.linewidth": 1,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.bottom": True,
            "axes.spines.left": True,
            "axes.grid": True,
            "grid.alpha": 0.7,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "axes.prop_cycle": cycler("color", ["#10A37F", "#147960", "#024736"]),
            "lines.linewidth": 1.5,
            "lines.markeredgewidth": 0.0,
            "scatter.marker": "x",
        }
    )

    # ========== Config ==========
    metrics_info = {
        "Question Word accuracy": ("wh", 0, 0.8),
        "Question Category accuracy": ("uiuc", 0, 0.6),
        "BLEU": ("bleu", 0, 0.8),
        "BERTScore": ("bert", 0, 0.85),
        # "QA accuracy": ("qa_accuracy", 20, 85),
        "QA accuracy": ("qa_accuracy", 0.25, 0.85),
    }

    regime_label = {"new_subject": "New Participant", "new_item": "New Text"}

    # if do_variations:
    #     method_labels = {
    #         "f1_generated": "DalEye-Llama f1",
    #         "w1_generated": "DalEye-Llama w1",
    #         "b1_generated": "DalEye-Llama b1",
    #         "f2_generated": "DalEye-Llama f2",
    #         "w2_generated": "DalEye-Llama w2",
    #         "b2_generated": "DalEye-Llama b2",
    #     }
    # else:
    method_labels = {
        # "LLaVA_text_only_generated": "Text-only LLaVA-OneVision",
        # "LLaVA_generated": "DalEye-LLaVA",
        "distractor_diff": "Incorrect Human (different critical span)",
        "distractor_same": "Incorrect Human (same critical span)",
        "arbitrary": "Text-only Llama 3.1",
        "f1_generated": "DalEye-Llama",
        "GPT_only_text_generated": "Text-only GPT-4o-mini",
        "4o_generated": "DalEye-GPT",
        "Gemini_arbitrary_generated": "Arbitrary Gemini 3",
        "Gemini_zero_shot_generated": "Gemini zero-shot",
        "Gemini_few_shot_generated": "Gemini few-shot",
    }

    method_keys = list(method_labels.keys())
    methods_updated = [method_labels[m] for m in method_keys]

    # Colors (must match number/order of method_keys)
    colors = [
        # "#CE93D8",
        # "#8E24AA",
        "#91BFD9",
        "#2A6E9B",
        "#B0DC8F",
        "#338B28",
        "#F29CA3",
        "#E91E63",
        "#FFD54F",
        "#FFA000",
        "#EF6C00",
    ]

    regimes = [regime_label["new_subject"], regime_label["new_item"]]

    # ========== Prep helpers ==========
    def get_vals_and_err(
        df: pd.DataFrame, metric_key: str, eval_regime_key: str, method_order
    ):
        """Returns lists aligned to method_order for values and ci."""
        sub = df[(df["type"] == metric_key) & (df["eval_regime"] == eval_regime_key)]
        by_method = {
            qt: (row["accuracy"], row["ci"])
            for qt, row in sub.groupby("question_type").first().iterrows()
        }
        vals = [by_method[m][0] for m in method_order]
        errs = [by_method[m][1] for m in method_order]
        return vals, errs

    # ========== Plot ==========
    fig, axs = plt.subplots(1, len(metrics_info), figsize=(24, 10))

    group_width = 0.9
    bar_width = group_width / 2.4
    x = np.arange(len(method_keys))

    for ax_idx, (metric_label, (metric_key, min_y, max_y)) in enumerate(
        metrics_info.items()
    ):
        ax = axs[ax_idx]

        # New Participant
        vals_np, err_np = get_vals_and_err(
            results_df, metric_key, "new_subject", method_keys
        )
        # New Text
        vals_ni, err_ni = get_vals_and_err(
            results_df, metric_key, "new_item", method_keys
        )

        offset = bar_width / 2
        x_np = x - offset
        x_ni = x + offset

        ax.bar(
            x_np,
            vals_np,
            yerr=err_np,
            capsize=3,
            color=colors,
            alpha=1.0,
            width=bar_width,
            linewidth=0,
        )
        ax.bar(
            x_ni,
            vals_ni,
            yerr=err_ni,
            capsize=3,
            color=colors,
            alpha=1,
            width=bar_width,
            linewidth=0.5,
            hatch=r"\\",
        )

        # Mark best performing model per regime with a star
        best_np_idx = int(np.argmax(vals_np))
        best_ni_idx = int(np.argmax(vals_ni))
        star_offset = max_y * 0.03  # small offset above the bar + error bar

        _star_size = 28
        _ms = MarkerStyle("*")
        _star_path = _ms.get_path().transformed(_ms.get_transform())

        # New Participant: solid filled star
        _da_np = DrawingArea(_star_size, _star_size, _star_size / 2, _star_size / 2)
        _patch_np = PathPatch(
            _star_path.transformed(Affine2D().scale(_star_size / 2)),
            facecolor=colors[best_np_idx],
            edgecolor="none",
            linewidth=0,
        )
        _da_np.add_artist(_patch_np)
        _ab_np = AnnotationBbox(
            _da_np,
            (
                x_np[best_np_idx],
                vals_np[best_np_idx] + err_np[best_np_idx] + star_offset,
            ),
            frameon=False,
            zorder=5,
        )
        ax.add_artist(_ab_np)

        # New Text: hatched star
        _da_ni = DrawingArea(_star_size, _star_size, _star_size / 2, _star_size / 2)
        _patch_ni = PathPatch(
            _star_path.transformed(Affine2D().scale(_star_size / 2)),
            facecolor=colors[best_ni_idx],
            edgecolor="none",
            alpha=1,
            hatch=r"\\\\",
            linewidth=0.4,
        )
        _da_ni.add_artist(_patch_ni)
        _ab_ni = AnnotationBbox(
            _da_ni,
            (
                x_ni[best_ni_idx],
                vals_ni[best_ni_idx] + err_ni[best_ni_idx] + star_offset,
            ),
            frameon=False,
            zorder=5,
        )
        ax.add_artist(_ab_ni)

        ax.set_title(metric_label, pad=40)
        ax.set_ylim(bottom=min_y, top=max_y)
        if metric_key == "qa_accuracy":
            ax.set_yticks([0.25, 0.45, 0.65, 0.85])
        if metric_key == "bert":
            ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
        ax.set_xticks([])
        ax.grid(False)

    plt.tight_layout(rect=(0, 0.30, 1, 0.85), w_pad=2.5)

    # ========== Legends ==========
    # --- Regime legend (unchanged) ---
    regime_handles = [
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor="#FFFFFF",
            alpha=1.0,
            edgecolor="black",
            label="New Participant",
        ),
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor="#FFFFFF",
            alpha=0.55,
            edgecolor="black",
            hatch=r"\\\\",
            label="New Text",
        ),
    ]

    def _wrap_label(lab: str) -> str:
        # keep fontsize, reduce width by breaking before parenthesis
        if " (" in lab:
            left, right = lab.split(" (", 1)
            return f"{left}\n({right}"
        return lab

    # --- handles for each model (using wrapped labels only for legend display) ---
    methods_wrapped = [_wrap_label(l) for l in methods_updated]
    handle_map = {
        lab_wrapped: plt.Rectangle((0, 0), 0.6, 0.6, facecolor=color)
        for lab_wrapped, color in zip(methods_wrapped, colors)
    }

    cols = [
        # [
        #     _wrap_label(method_labels["LLaVA_text_only_generated"]),
        #     _wrap_label(method_labels["LLaVA_generated"]),
        # ],
        [
            _wrap_label(method_labels["distractor_diff"]),
            _wrap_label(method_labels["distractor_same"]),
        ],
        [
            _wrap_label(method_labels["arbitrary"]),
            _wrap_label(method_labels["f1_generated"]),
        ],
        [
            _wrap_label(method_labels["GPT_only_text_generated"]),
            _wrap_label(method_labels["4o_generated"]),
        ],
        [
            _wrap_label(method_labels["Gemini_arbitrary_generated"]),
            _wrap_label(method_labels["Gemini_zero_shot_generated"]),
            _wrap_label(method_labels["Gemini_few_shot_generated"]),
        ],
    ]

    # Make space for legends (top regime + bottom methods)
    fig.subplots_adjust(bottom=0.46, top=0.76)

    # Evenly-spaced, fixed-width legend columns for methods
    y_top = 0.29
    left_margin = 0.1
    right_margin = 0.97
    col_width = (right_margin - left_margin) / len(cols)

    method_legends = []
    for i, col_labels in enumerate(cols):
        col_handles = [handle_map[l] for l in col_labels]

        leg = fig.legend(
            col_handles,
            col_labels,
            loc="upper left",
            bbox_to_anchor=(left_margin + i * col_width, y_top, col_width, 0.1),
            bbox_transform=fig.transFigure,
            mode="expand",
            frameon=False,
            fontsize=23,
            handletextpad=0.6,
            handlelength=1.0,
            labelspacing=0.6,
            borderaxespad=0.0,
        )
        method_legends.append(leg)
        fig.add_artist(leg)

    regime_legend = fig.legend(
        regime_handles,
        regimes,
        ncol=len(regime_handles),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.95),
        bbox_transform=fig.transFigure,
        frameon=False,
        fontsize=23,
        columnspacing=1.2,
        handlelength=1.0,
    )

    # When saving, include legends to avoid cropping
    plt.savefig(save_path, dpi=300, bbox_extra_artists=(*method_legends, regime_legend))


if __name__ == "__main__":
    do_variations = False
    base_path = (
        Path("ln_shared_data")
        / "question_decoding_generation_analysis"
        / "mixed_effects"
    )

    results_df = pd.read_csv(base_path / "statistical_results.csv")
    save_path = (
        base_path / "question_reconstruction_mixed_effects_no_llava_no_fold_index.pdf"
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plot_question_reconstruction(results_df=results_df, save_path=save_path)
    print(f"Figure saved to {save_path}")
