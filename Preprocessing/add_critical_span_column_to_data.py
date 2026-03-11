import re

import pandas as pd
import spacy
from text_metrics.utils import get_parsing_features
from tqdm import tqdm


def get_critical_span_and_non_critical_span_text(row, span_idx_column):
    # Given a row from the dataframe, extract the text corresponding to the critical span indices
    # and return a dictionary with two lists: 'critical_spans' and 'non_critical_spans'
    paragraph = row["paragraph"]
    words = paragraph.split()
    span_indices = row.get(span_idx_column, "")

    # Handle missing or NaN values
    if pd.isna(span_indices) or span_indices == "":
        raise ValueError("Missing critical_span_indices")

    # span_indices is a string with format list of tuples, each tuple is (start,end)
    # e.g. "[(10,20), (30,40)]"
    span_indices = span_indices.strip("[]")

    # remove all spaces to standardize format
    span_indices = span_indices.replace(" ", "")

    # Use regex to find all (start,end) pairs; this tolerates optional spaces after the comma.
    pairs = re.findall(r"\((\d+)\s*,\s*(\d+)\)", span_indices)

    # Convert to list of tuples with integers
    critical_ranges = [(int(s), int(e)) for s, e in pairs]

    # Create a set of all critical span indices
    critical_indices = set()
    for start, end in critical_ranges:
        critical_indices.update(range(start, end))

    # Extract critical and non-critical spans
    critical_spans = []
    non_critical_spans = []

    # Group consecutive indices for critical spans
    for start, end in critical_ranges:
        critical_spans.append(" ".join(words[start:end]))

    # Group consecutive indices for non-critical spans
    non_critical_indices = [i for i in range(len(words)) if i not in critical_indices]

    if non_critical_indices:
        # Group consecutive non-critical indices into spans
        current_span_start = non_critical_indices[0]
        current_span_end = non_critical_indices[0]

        for i in range(1, len(non_critical_indices)):
            if non_critical_indices[i] == current_span_end + 1:
                # Continue current span
                current_span_end = non_critical_indices[i]
            else:
                # End current span and start new one
                non_critical_spans.append(
                    " ".join(words[current_span_start : current_span_end + 1])
                )
                current_span_start = non_critical_indices[i]
                current_span_end = non_critical_indices[i]

        # Add the last span
        non_critical_spans.append(
            " ".join(words[current_span_start : current_span_end + 1])
        )

    # concatenate spans into single strings
    critical_spans = " ".join(critical_spans)
    non_critical_spans = " ".join(non_critical_spans)

    return {"spans": critical_spans, "non_spans": non_critical_spans}


def add_critical_span_and_non_critical_span_text(
    input_path, output_path, only_hunting_first_reading, nrows=None
):
    print("Loading data")
    # add new columns for critical and non-critical span text to the dataframe
    df = pd.read_csv(input_path, low_memory=False, nrows=nrows)
    if only_hunting_first_reading:
        # print distribtuion of reading_type and question_type
        print(f"Original dataframe size: {len(df)}")
        print("Reading type distribution:")
        print(df["repeated_reading_trial"].value_counts())
        print("Question type distribution:")
        print(df["question_preview"].value_counts())
        # filter to only hunting questions and first reading trials
        df = df[(df["question_preview"] == True) & (df["repeated_reading_trial"] == 0)]
        print(f"Filtered dataframe size: {len(df)}")

    # Enable tqdm for pandas operations
    tqdm.pandas(desc="Processing critical spans")

    # Apply the function and extract the CS and non-cs
    span_results = df.progress_apply(
        lambda row: get_critical_span_and_non_critical_span_text(
            row, "critical_span_indices"
        ),
        axis=1,
    )
    # Create separate columns for critical and non-critical spans
    df["critical_span_text_united"] = span_results.apply(lambda x: x["spans"])
    df["non_critical_span_text_united"] = span_results.apply(lambda x: x["non_spans"])

    # Apply the function and extract the distractor
    span_results = df.progress_apply(
        lambda row: get_critical_span_and_non_critical_span_text(
            row, "distractor_span_indices"
        ),
        axis=1,
    )
    # Create separate columns for critical and non-critical spans
    df["distractor_span_text_united"] = span_results.apply(lambda x: x["spans"])

    df.to_csv(output_path, index=False)


def add_content_words_unigram(input_path, output_path, nrows=None):
    print("Loading data")
    # add new columns for critical and non-critical span text to the dataframe
    df = pd.read_csv(input_path, low_memory=False, nrows=nrows)
    old_df_size = len(df)
    # Enable tqdm for pandas operations
    tqdm.pandas(desc="Processing content words")

    trials_df = df[
        ["participant_id", "TRIAL_INDEX", "is_content_word", "IA_LABEL"]
    ].groupby(["participant_id", "TRIAL_INDEX"])
    # for each group, concatenate words in IA_label where is_content_word==TRUE
    content_words_series = trials_df.progress_apply(
        lambda group: " ".join(
            group[group["is_content_word"] == True]["IA_LABEL"].astype(str).tolist()
        )
    )
    # reset index to merge back to original dataframe
    content_words_series = content_words_series.reset_index().rename(
        columns={0: "content_words_unigram"}
    )
    # merge back to original dataframe
    df = df.merge(
        content_words_series, on=["participant_id", "TRIAL_INDEX"], how="left"
    )
    assert len(df) == old_df_size, "Dataframe size changed after merging content words"
    print("Old dataframe size:", old_df_size)
    print("New dataframe size:", len(df))
    df.to_csv(output_path, index=False)


def verify_cs_manually(output_path):
    # Load a sample of the data and print out critical spans for manual verification
    df = pd.read_csv(output_path, nrows=10000)
    groups = df.groupby(["participant_id", "TRIAL_INDEX"])
    groups_df = (
        groups[
            [
                "critical_span_text_united",
                "non_critical_span_text_united",
                "paragraph",
                "critical_span_indices",
                "distractor_span_text_united",
                "distractor_span_indices",
            ]
        ]
        .first()
        .reset_index()
    )
    for row in groups_df.itertuples():
        print(f"Participant: {row.participant_id}, Trial: {row.TRIAL_INDEX}")
        print(f"Paragraph: {row.paragraph}")
        print(f"Critical Span Indices: {row.critical_span_indices}")
        print(f"Critical Span Text: {row.critical_span_text_united}")
        print(f"Non-Critical Span Text: {row.non_critical_span_text_united}")
        print(f"Distractor Span Indices: {row.distractor_span_indices}")
        print(f"Distractor Span Text: {row.distractor_span_text_united}")
        print("-" * 50)


def save_SQUAD_and_add_outside_CS(df_squad: pd.DataFrame, output_path: str):
    # add a column for text outside CS in SQUAD dataset
    def get_outside_cs_text(row):
        paragraph = row["context"]
        answer_start = row["answers"]["answer_start"][0]
        answer_text = row["answers"]["text"][0]
        answer_end = answer_start + len(answer_text.split())
        paragraph_outside_cs = paragraph[:answer_start] + paragraph[answer_end:]
        words = paragraph_outside_cs.split()
        return " ".join(words)

    tqdm.pandas(desc="Adding outside CS text to SQUAD")
    df_squad["outside_CS"] = df_squad.progress_apply(get_outside_cs_text, axis=1)
    df_squad["plain_answer"] = df_squad["answers"].progress_apply(
        lambda ans: ans["text"][0]
    )
    df_squad.to_csv(output_path, index=False)


def extract_content_words(text: str, parsing_model) -> str:
    if not isinstance(text, str):
        return ""
    text_parsing = get_parsing_features(text=text, spacy_model=parsing_model)
    text_content_words = " ".join(
        list(text_parsing[text_parsing["Is_Content_Word"]]["Token"])
    )
    return text_content_words


def add_content_words_to_SQUAD(input_path: str, output_path: str, nrows=None):
    print("Loading SQUAD data")
    parsing_model = spacy.load("en_core_web_sm")

    df_squad = pd.read_csv(input_path, nrows=nrows)
    tqdm.pandas(desc="Extracting content words from SQUAD")
    df_squad["context_content_words"] = df_squad.progress_apply(
        lambda row: extract_content_words(row["context"], parsing_model), axis=1
    )
    df_squad.to_csv(output_path, index=False)
    df_squad["plain_answer_content_words"] = df_squad.progress_apply(
        lambda row: extract_content_words(row["plain_answer"], parsing_model), axis=1
    )
    df_squad.to_csv(output_path, index=False)
    df_squad["outside_CS_content_words"] = df_squad.progress_apply(
        lambda row: extract_content_words(row["outside_CS"], parsing_model), axis=1
    )
    df_squad.to_csv(output_path, index=False)
    df_squad["question_content_words"] = df_squad.progress_apply(
        lambda row: extract_content_words(row["question"], parsing_model), axis=1
    )
    df_squad.to_csv(output_path, index=False)
