import pandas as pd
from pathlib import Path

def add_columns_to_df(df_1, df_2):
    # add all columns of df_2 to df_1 using the row index as the key
    for column in df_2.columns:
        df_1[column] = df_2[column]
    
    return df_1


if __name__ == "__main__":

    for fold in range(10):
        metadata_path = f"ln_shared_data/question-decoding-data/DalEyeGPT_Inputs/fixations_next_sac_fixations_none_paragraph_feat_word_index_word_duration_next_saccade_direction_textual_material_between/folds/fold_{fold}/text_scanpaths_test_fold={fold}_regime=all.csv" 
        gpt_generations_path = f"ln_shared_data/question-decoding-data/DalEyeGPT_only_text_output/fine_tune_results/fold_{fold}/results_test_fold={fold}_regime=all.csv"
        output_path = f"ln_shared_data/question-decoding-data/DalEyeGPT_only_text_output/merged_results_with_metadata/fold_{fold}/results_test_fold={fold}_regime=all.csv"
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        df_gpt_generations = pd.read_csv(gpt_generations_path)
        # rename the column "output" to "generated_question"
        df_gpt_generations = df_gpt_generations.rename(columns={"output": "generated_question"})  # TODO: make it work

        df_metadata = pd.read_csv(metadata_path)
        df_merged = add_columns_to_df(df_gpt_generations, df_metadata)
        assert len(df_merged) == len(df_gpt_generations) and len(df_gpt_generations) == len(df_metadata), "The number of rows in the merged dataframe does not match the number of rows in the original dataframes."
        df_merged.to_csv(output_path, index=False)