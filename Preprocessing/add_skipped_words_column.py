import pandas as pd
from tqdm import tqdm

tqdm.pandas()  # Enable tqdm for pandas operations


def add_skipped_words_column():
    OUTPUT_PATH = "fixations_paragraph_with_skipped_words.csv"
    trial_keys = [
        "participant_id",
        "unique_paragraph_id",
        "same_critical_span",
        "question",
    ]
    # df_fixations = pd.read_csv("fixations_paragraph_smaples.csv")
    df_fixations = pd.read_csv(
        "ln_shared_data/onestop/OneStop_v1_20250126/lacclab_processed/fixations_Paragraph.csv"
    )

    grouped = df_fixations.groupby(trial_keys)
    for _, group_data in tqdm(grouped):
        IA_Labels = group_data["paragraph"].iloc[0].split()
        skipped_words = []
        last_index = group_data.index[-1]
        for _, row in group_data.iterrows():
            # check if this is the last row in the group
            if row.name == last_index:
                skipped_words.append("")
                continue
            current_IA_index = (
                row["CURRENT_FIX_NEAREST_INTEREST_AREA"] - 1
            )  # minus 1 to convert to 0-based index
            next_IA_index = (
                int(row["NEXT_FIX_NEAREST_INTEREST_AREA"]) - 1
            )  # minus 1 to convert to 0-based index
            if current_IA_index - 1 <= next_IA_index <= current_IA_index + 1:
                skipped_words.append("")
            else:
                # Get the skipped words between the two indices
                if next_IA_index < current_IA_index:
                    skipped = IA_Labels[next_IA_index + 1 : current_IA_index]
                else:
                    skipped = IA_Labels[current_IA_index + 1 : next_IA_index]
                skipped_words.append(" ".join(skipped))

        # Add skipped words to each row of df_fixations from the same group
        df_fixations.loc[group_data.index, "NEXT_SAC_SKIPPED_WORDS"] = skipped_words

    # Save the modified DataFrame
    df_fixations.to_csv(OUTPUT_PATH, index=False)


if __name__ == "__main__":
    add_skipped_words_column()
