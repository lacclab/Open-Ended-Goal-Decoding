import pandas as pd
from question_reconstruction_utils import assert_all_columns_exist

test_df = pd.read_csv(
    "notebooks/question-decoding/outputs/test_questions_df_final_enriched_full.csv"
)
# remove columns ending with _x or _y
test_df = test_df.loc[:, ~test_df.columns.str.endswith(("_x", "_y"))]
# test_df = test_df.loc[:, ~test_df.columns.str.startswith(("LLaVA_text_only"))]

# List of CSV files  that you want to merge with the test_df
csv_files = [
    # "Gemini_few_shot",
    # "Gemini_arbitrary",
    # "LLaVA",
    "LLaVA_text_only",
    # "GPT_only_text",
]

# Full list (add 'generated' to the end of each):
question_types = [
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
    "LLaVA_text_only_generated",
]


merge_columns = [
    "unique_paragraph_id",
    "participant_id",
    # "eval_regime",
    "fold_index",
    "eval_type",
]

# Loop through each CSV file and merge
for prefix in csv_files:
    df = pd.read_csv(f"notebooks/question-decoding/outputs/{prefix}.csv")
    columns_to_merge = [
        f"{prefix}_generated_question_UIUCCategory",
        f"{prefix}_generated_type_formatted",
        f"rc_abcd_{prefix}_generated_question",
        f"{prefix}_generated_question",
    ]
    print(len(test_df), len(df))

    # remove the columns if they already exist in test_df
    for col in columns_to_merge:
        if col in test_df.columns:
            test_df = test_df.drop(columns=[col])
    columns_to_merge += merge_columns
    test_df = test_df.merge(df[columns_to_merge], on=merge_columns, validate="m:1")


def format_uiuc(column):
    return (
        column.str.replace("LOCATION", "Location")
        .str.replace("DESCRIPTION", "Description")
        .str.replace(" DESCRIPTION", "Description")
        .str.replace("DESCREASONIPTION", "Description")
        .str.replace("DESRIPTION", "Description")
        .str.replace(" Description", "Description")
        .str.replace("REASON", "Reason")
        .str.replace("REAASON", "Reason")
        .str.replace("HUMAN", "Human")
        .str.replace("NUMERIC", "Numeric")
        .str.replace("ENTITY", "Entity")
        .str.replace("MANNER", "Manner")
        .str.replace("DEFINITION", "Definitions")
    )


for question_type in question_types:
    test_df[f"{question_type}_question_UIUCCategory"] = format_uiuc(
        test_df[f"{question_type}_question_UIUCCategory"]
    )
    test_df[f"{question_type}_question"] = test_df[f"{question_type}_question"].fillna(
        " "
    )
    test_df[f"{question_type}_question_UIUCCategory"] = test_df[
        f"{question_type}_question_UIUCCategory"
    ].fillna("Other")

assert_all_columns_exist(test_df, question_types)

test_df.to_csv(
    "notebooks/question-decoding/outputs/test_questions_df_final_enriched_full.csv",
    index=False,
)
