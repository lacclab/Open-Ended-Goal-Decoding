import os

import pandas as pd
from tqdm import tqdm

folds = list(range(10))


def _get_filenames(fold: int):
    return [
        f"text_scanpaths_test_fold={fold}_regime=all.csv",
        f"text_scanpaths_test_fold={fold}_regime=new_item_and_subject.csv",
        f"text_scanpaths_test_fold={fold}_regime=new_item.csv",
        f"text_scanpaths_test_fold={fold}_regime=new_subject.csv",
        f"text_scanpaths_train_fold={fold}.csv",
        f"text_scanpaths_val_fold={fold}_regime=all.csv",
        f"text_scanpaths_val_fold={fold}_regime=new_item_and_subject.csv",
        f"text_scanpaths_val_fold={fold}_regime=new_item.csv",
        f"text_scanpaths_val_fold={fold}_regime=new_subject.csv",
    ]


f1 = "ln_shared_data/question-decoding-data/DalEyeLlama_Scanpaths_Input_final/fixations_next_sac_fixations_none_paragraph_feat_word_index_word_duration_next_saccade_direction_textual_material_between/folds"
f2 = "ln_shared_data/question-decoding-data/DalEyeLlama_Scanpaths_Input_final/words_saccades_words_none_paragraph_feat_word_index_word_total_dwell_time_incoming_forward_saccades_incoming_backward_saccades_outgoing_forward_saccades_outgoing_backward_saccades/folds"
new_folder = "ln_shared_data/question-decoding-data/DalEyeLlama_Scanpaths_Input_final/merged_fixations_next_sac_words_saccades/folds"
for fold in tqdm(folds):
    for filename in _get_filenames(fold):
        df1 = pd.read_csv(f"{f1}/fold_{fold}/{filename}")
        df2 = pd.read_csv(f"{f2}/fold_{fold}/{filename}")
        assert len(df1) == len(df2)

        text1 = df1["text"]
        text2 = df2["text"]

        # foreach item in text1 add " Word data:text2.split("Word data:")[-1]
        # do it vectorized
        text2_suffix = text2.str.split("Word data:").str[-1]

        df1["text"] = text1 + "\n\n Word data:" + text2_suffix

        os.makedirs(f"{new_folder}/fold_{fold}", exist_ok=True)

        df1.to_csv(f"{new_folder}/fold_{fold}/{filename}", index=False)
