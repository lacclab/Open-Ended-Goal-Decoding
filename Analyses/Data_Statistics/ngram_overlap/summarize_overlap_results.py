import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def create_average_overlap_df(
    onestop_prediction_and_overlap_df: pd.DataFrame,
    squad_overlap_df: pd.DataFrame,
    output_path: str,
) -> pd.DataFrame:
    # get average of each column and save to csv
    overlap_dfs = []
    onestop_overlap_df = (
        onestop_prediction_and_overlap_df.select_dtypes(include=["number"])
        .mean()
        .reset_index()
    )
    onestop_overlap_df.columns = ["measure_name", "average_value"]
    onestop_overlap_df["average_value"] = onestop_overlap_df["average_value"].round(3)
    onestop_overlap_df["dataset_name"] = "onestop"
    overlap_dfs.append(onestop_overlap_df)

    squad_average_df = (
        squad_overlap_df.select_dtypes(include=["number"]).mean().reset_index()
    )
    squad_average_df.columns = ["measure_name", "average_value"]
    squad_average_df["average_value"] = squad_average_df["average_value"].round(3)
    squad_average_df["dataset_name"] = "squad"
    overlap_dfs.append(squad_average_df)

    average_overlap_df = pd.concat(overlap_dfs, ignore_index=True)
    average_overlap_df = average_overlap_df[
        ~average_overlap_df["measure_name"].isin(["label", "correct_question_prob"])
    ]
    average_overlap_df.to_csv(output_path, index=False)
    return average_overlap_df


def add_descriptor_columns_to_average_df(
    average_overlap_df: pd.DataFrame,
) -> pd.DataFrame:
    # add columns describing the measure
    possible_text_parts = [
        "CS",
        "non-CS",
        "all_paragraph",
        "distractor",
        "paragraph_SQUAD",
        "SQUAD_outside_CS",
        "SQUAD_CS",
    ]
    possible_measures = [
        "BLEU_question_as_prediction",
        "BLEU_question_as_reference",
        "rouge-1-p",
        "rouge-1-r",
        "rouge-1-f",
        "rouge-2-p",
        "rouge-2-r",
        "rouge-2-f",
        "rouge-l-p",
        "rouge-l-r",
        "rouge-l-f",
        "content_words_rouge-1-p",
        "content_words_rouge-1-r",
        "content_words_rouge-1-f",
        "BLEU",
    ]

    # format of measure_name: {text_part}_{measure}
    text_parts = []
    measures = []
    for _, row in average_overlap_df.iterrows():
        measure_name = row["measure_name"]
        matched_text_part = None
        matched_measure = None
        for text_part in possible_text_parts:
            if measure_name.startswith(text_part):
                matched_text_part = text_part
                break
        for measure in possible_measures:
            if measure == measure_name.replace(f"{matched_text_part}_", ""):
                matched_measure = measure
                break
        text_parts.append(matched_text_part)
        measures.append(matched_measure)

    average_overlap_df["text_part"] = text_parts
    average_overlap_df["measure"] = measures
    return average_overlap_df


def create_barplot_of_averages(average_overlap_df: pd.DataFrame, output_path: str):
    # create barplot such that each group of bars is a measure and each color is a text part
    plt.figure(figsize=(12, 6))
    sns.barplot(
        data=average_overlap_df, x="measure", y="average_value", hue="text_part"
    )
    plt.title("Average Overlap Measures by Text Part")
    plt.ylabel("Average Value")
    plt.xlabel("Measure")
    plt.legend(title="Text Part")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
