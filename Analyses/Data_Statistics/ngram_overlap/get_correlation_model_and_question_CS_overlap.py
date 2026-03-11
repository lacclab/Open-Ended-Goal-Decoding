import pandas as pd
from rouge import Rouge
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
from typing import List
from text_metrics.utils import get_parsing_features
import spacy
import evaluate
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import spacy
from rouge import Rouge
from scipy.stats import pearsonr
from text_metrics.utils import get_parsing_features
from tqdm import tqdm

PASSAGE_PARTS_NAMES = {
    "critical_span_text_united": "CS",
    "non_critical_span_text_united": "non-CS",
    "paragraph": "all_paragraph",
    "distractor_span_text_united": "distractor",
    "content_words_unigram": "content_words",
    "context": "paragraph_SQUAD",
    "plain_answer": "SQUAD_CS",
    "outside_CS": "SQUAD_outside_CS",
}

SPACY_MODEL = spacy.load("en_core_web_sm")
BLUE_EVAL = evaluate.load("bleu")


def get_BLEU_overlap(question: str, reference_text: str, measure_name: str):
    # calculate BLEU overlap between question and reference_text
    if question == "" or reference_text == "":
        return 0.0
    if measure_name == "BLEU_question_as_prediction":
        scores = BLUE_EVAL.compute(
            predictions=[question], references=[reference_text], smooth=True
        )
    elif measure_name == "BLEU_question_as_reference":
        scores = BLUE_EVAL.compute(
            predictions=[reference_text], references=[question], smooth=True
        )
    else:
        raise ValueError(f"measure name is not supported for BLEU: {measure_name}")
    return scores["bleu"]


def get_content_words_rouge_overlap(
    question: str,
    reference_text: str,
    measure_name: str,
    parsing_model,
    do_need_content_words_parsing: bool,
):
    # extract content words from question and reference text, then compute rouge overlap (only unigram supported)
    new_measure_name = measure_name.replace("content_words_", "")
    ngram_type = measure_name.split("-")[1]
    if ngram_type != "1":
        raise ValueError(
            f"Only rouge-1 is supported for content words overlap, got: {measure_name}"
        )

    if (
        question == ""
        or reference_text == ""
        or (not isinstance(question, str))
        or (not isinstance(reference_text, str))
        or question is None
        or reference_text is None
    ):
        return 0.0

    if do_need_content_words_parsing:
        question_parsing = get_parsing_features(
            text=question, spacy_model=parsing_model
        )
        question_content_words = " ".join(
            list(question_parsing[question_parsing["Is_Content_Word"]]["Token"])
        )

        reference_parsing = get_parsing_features(
            text=reference_text, spacy_model=parsing_model
        )
        reference_content_words = " ".join(
            list(reference_parsing[reference_parsing["Is_Content_Word"]]["Token"])
        )
    else:
        question_content_words = question
        reference_content_words = reference_text

    return get_rouge_overlap(
        question_content_words, reference_content_words, new_measure_name
    )


def get_rouge_overlap(question: str, reference_text: str, measure_name: str):
    # calculate ROUGE overlap between question and reference_text
    if question == "" or reference_text == "":
        return 0.0
    rouge = Rouge()
    scores = rouge.get_scores(question, reference_text)
    ngram_type = measure_name.split("-")[1]
    precision_recall_f1 = measure_name.split("-")[2]
    precision_recall_f1_name_map = {
        "p": "p",
        "r": "r",
        "f": "f",
        "precision": "p",
        "recall": "r",
        "f1": "f",
    }
    return scores[0][f"rouge-{ngram_type}"][
        precision_recall_f1_name_map[precision_recall_f1]
    ]


def get_overlap_measure_row(
    question,
    reference_text: str,
    measure_name: str,
    dataset_name: str,
    question_content_words: str,
    reference_text_content_words: str,
):
    # calculate a single overlap measure between question and reference_text (for a single row)
    if measure_name.startswith("content_words_"):
        if dataset_name == "squad":
            question = question_content_words
            reference_text = reference_text_content_words
    if (
        question == ""
        or reference_text == ""
        or (not isinstance(question, str))
        or (not isinstance(reference_text, str))
    ):
        return 0.0

    # make sure that question and reference_text are not only punctuation or whitespace, for rouge not to collapse
    if (
        "".join(
            char
            for char in reference_text
            if char not in string.punctuation and not char.isspace()
        )
        == ""
        or "".join(
            char
            for char in question
            if char not in string.punctuation and not char.isspace()
        )
        == ""
    ):
        return 0.0

    question = question.lower()
    reference_text = reference_text.lower()
    if measure_name.startswith("rouge"):
        return get_rouge_overlap(question, reference_text, measure_name)
    elif measure_name.startswith("content_words_"):
        return get_content_words_rouge_overlap(
            question,
            reference_text,
            measure_name,
            SPACY_MODEL,
            dataset_name == "onestop",
        )
    elif measure_name.startswith("BLEU"):
        return get_BLEU_overlap(question, reference_text, measure_name)
    else:
        raise ValueError(f"measure name is not supported yet: {measure_name}")


def overlap_row(
    row, measures_names: List[str], reference_text_column: str, dataset_name: str
):
    # calculate all overlap measures between question and some reference text column
    question = row["question"]
    reference_text = row[reference_text_column]
    if dataset_name == "squad":
        question_content_words = row["question_content_words"]
        reference_text_content_words = row[f"{reference_text_column}_content_words"]
    returned_measures = {}
    for measure_name in measures_names:
        if dataset_name == "squad":
            measure_value = get_overlap_measure_row(
                question,
                reference_text,
                measure_name,
                dataset_name,
                question_content_words,
                reference_text_content_words,
            )
        else:
            measure_value = get_overlap_measure_row(
                question,
                reference_text,
                measure_name,
                dataset_name,
                question_content_words=None,
                reference_text_content_words=None,
            )
        returned_measures[measure_name] = measure_value
    return returned_measures


def compute_overlap(
    input_data,
    output_path,
    measures_names: List[str],
    reference_text_columns: List[str],
    dataset_name: str,
    nrows: int = None,
):
    # Calculate overlap measures between question and reference text columns. For OneStop, inuput_data is a path to csv file. For SQUAD, input_data is a dataframe

    if dataset_name.lower() == "onestop":
        # OneStop dataset processing
        print("Loading OneStop data")
        loaded_columns = [
            "unique_paragraph_id",
            "same_critical_span",
            "question",
        ] + reference_text_columns
        df = pd.read_csv(
            input_data, low_memory=False, usecols=loaded_columns, nrows=nrows
        )
        trials_df = (
            df.groupby(["unique_paragraph_id", "same_critical_span"])
            .first()
            .reset_index()
            .rename(columns={"same_critical_span": "question_label"})
        )
        output_columns = ["unique_paragraph_id", "question_label"]
    elif dataset_name.lower() == "squad":
        # SQUAD dataset processing
        print("Processing SQUAD data")
        loaded_columns = (
            ["id", "question"]
            + reference_text_columns
            + [f"{col}_content_words" for col in reference_text_columns]
            + ["question_content_words"]
        )
        trials_df = input_data[loaded_columns].copy()
        trials_df = trials_df.rename(columns={"id": "unique_paragraph_id"})
        output_columns = ["unique_paragraph_id"]
    else:
        raise ValueError(
            f"Unsupported dataset_name: {dataset_name}. Use 'onestop' or 'squad'."
        )

    trials_df["dataset_name"] = dataset_name

    tqdm.pandas(desc="Processing overlaps")
    added_measures_columns = []

    for reference_text_column in reference_text_columns:
        overlaps = trials_df.progress_apply(
            lambda row: overlap_row(
                row, measures_names, reference_text_column, dataset_name
            ),
            axis=1,
        )
        for measure_name in measures_names:
            measure_col_name = (
                f"{PASSAGE_PARTS_NAMES[reference_text_column]}_{measure_name}"
            )
            trials_df[measure_col_name] = overlaps.apply(lambda x: x[measure_name])
            added_measures_columns.append(measure_col_name)

        # mid level save
        if output_path is not None:
            trials_df.to_csv(output_path, index=False)

    trials_df = trials_df[output_columns + added_measures_columns + ["dataset_name"]]
    if output_path is not None:
        trials_df.to_csv(output_path, index=False)

    return trials_df


def get_correct_question_prob_row(row):
    # get the prediction probability for the correct question label
    prediction_prob = eval(row["prediction_prob"])
    label = row["label"]
    return prediction_prob[label]


def get_correct_question_prob_results(model_results_path):
    # load the model results csv and return a dataframe with key features and important ones
    df = pd.read_csv(model_results_path, low_memory=False)
    df = df[
        ["subjects", "items", "label", "eval_regime", "eval_type", "prediction_prob"]
    ]
    df["correct_question_prob"] = df.apply(get_correct_question_prob_row, axis=1)
    return df[
        [
            "subjects",
            "items",
            "label",
            "eval_regime",
            "eval_type",
            "correct_question_prob",
        ]
    ]


def get_prediction_prob_with_overlap(
    original_data_path,
    model_results_path,
    output_combined_path,
    measures_names: List[str],
    reference_text_columns: List[str],
    dataset_name: str,
    nrows: int = None,
):
    # merge model prediction probabilities with overlap measures
    if dataset_name != "onestop":
        raise ValueError(f"Unsupported dataset_name: {dataset_name}. Use 'onestop'.")
    model_df = get_correct_question_prob_results(model_results_path).rename(
        columns={"items": "unique_paragraph_id"}
    )
    # overlap_df = pd.read_csv(overlap_path, low_memory=False).rename(columns={"question_label": "label"})
    overlap_df = compute_overlap(original_data_path, None, measures_names, reference_text_columns, dataset_name=dataset_name, nrows=nrows).rename(columns={"question_label": "label"})
    merged_df = pd.merge(model_df, overlap_df, on=["unique_paragraph_id", "label"], how="inner")
    if output_combined_path is not None:
        merged_df.to_csv(output_combined_path, index=False)
    return merged_df


def get_pearson_correlation_column(df, column1, column2):
    # get pearson correlation and significance between two columns
    pearson_correlation, p_value = pearsonr(df[column1], df[column2])
    return pearson_correlation, p_value


def get_all_pearson_correlations(
    df, measures_names: List[str], reference_text_columns: List[str]
):
    # get all pearson correlations between overlap measures and correct_question_prob
    results = {}
    for reference_text_column in reference_text_columns:
        for measure_name in measures_names:
            col_name = f"{PASSAGE_PARTS_NAMES[reference_text_column]}_{measure_name}"
            correlation, p_value = get_pearson_correlation_column(
                df, col_name, "correct_question_prob"
            )
            results[col_name] = {"correlation": correlation, "p_value": p_value}
    return results


def get_correlations_for_eval_regimes(
    df,
    correlation_output_path,
    measures_names: List[str],
    reference_text_columns: List[str],
):
    # group by eval_regime, eval_type
    grouped = df.groupby(["eval_regime", "eval_type"])
    # create df with row for each eval_regime, eval_type and columns for each correlation
    correlation_rows = []
    for (eval_regime, eval_type), group in grouped:
        correlations = get_all_pearson_correlations(
            group, measures_names, reference_text_columns
        )
        row = {"eval_regime": eval_regime, "eval_type": eval_type}
        for key, value in correlations.items():
            row[f"{key}_correlation"] = round(value["correlation"], 3)
            row[f"{key}_p_value"] = round(value["p_value"], 3)
        correlation_rows.append(row)

    # also add a row for all eval_regimes combined for each eval_type
    correlations = get_all_pearson_correlations(
        df, measures_names, reference_text_columns
    )
    for eval_type in df["eval_type"].unique():
        row = {"eval_regime": "all", "eval_type": eval_type}
        for key, value in correlations.items():
            row[f"{key}_correlation"] = round(value["correlation"], 3)
            row[f"{key}_p_value"] = round(value["p_value"], 3)
        correlation_rows.append(row)

    correlation_df = pd.DataFrame(correlation_rows)
    if correlation_output_path is not None:
        correlation_df.to_csv(correlation_output_path, index=False)
    return correlation_df


# TODO: maybe to delete
def create_rouge_histograms(rouge_df, figures_path):
    sns.histplot(rouge_df["rouge-1-p"], bins=10)
    plt.title("Rouge-1 Precision Overlap between Question and Critical Span")
    plt.xlabel("Rouge-1 Precision")
    plt.ylabel("Count")
    plt.savefig(f"{figures_path}/rouge_1_precision_histogram.png")
    plt.clf()

    sns.histplot(rouge_df["rouge-2-p"], bins=10)
    plt.title("Rouge-2 Precision Overlap between Question and Critical Span")
    plt.xlabel("Rouge-2 Precision")
    plt.ylabel("Count")
    plt.savefig(f"{figures_path}/rouge_2_precision_histogram.png")
    plt.clf()

    sns.histplot(rouge_df["rouge-l-p"], bins=10)
    plt.title("Rouge-L Precision Overlap between Question and Critical Span")
    plt.xlabel("Rouge-L Precision")
    plt.ylabel("Count")
    plt.savefig(f"{figures_path}/rouge_L_precision_histogram.png")
    plt.clf()
