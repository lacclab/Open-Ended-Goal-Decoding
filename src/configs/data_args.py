"""Data arguments for the eye tracking data."""

import importlib
from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from src.configs.constants import ConfigName, Fields, NormalizationModes, Scaler
from src.configs.utils import register_config

GROUP = ConfigName.DATA


def default_report_preprocessing_func(df: pd.DataFrame) -> pd.DataFrame:
    """
    Default preprocessing function for the report data.

    Args:
        df (pd.DataFrame): The input DataFrame.

    Returns:
        pd.DataFrame: The preprocessed DataFrame.
    """
    # Example preprocessing logic
    return df


def resolve_callable(func_path: str) -> Callable:
    """
    Resolves a callable function from a given function path.

    Args:
        func_path (str): The path to the function.

    Returns:
        Callable: The resolved function.
    """
    if func_path is None:
        return lambda x: x  # Default no-op
    module_name, func_name = func_path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, func_name)


@register_config(group=GROUP)
@dataclass
class DataArgs:
    """
    A dataclass for storing configuration parameters for handling eye tracking data.

    Attributes:
        fold_index (int): Defines the test fold. +1 is also test. +2 is validation, rest (out of 10) are train.
        overwrite_data (bool): If True, overwrites the relevant TextDataSet and ETDataset.features even if they exist.
        resplit_items_subjects (bool): If True, resplits items and subjects. Careful if changed to False.
        subject_column (str): Column that defines the subject.
        unique_item_column (str): Column that defines an item. Equivalent to unique_item_columns concatenated and separated by "_".
        normalization_mode (NormalizationModes): Mode for normalization.
        normalization_type (Scaler): Type of scaler for normalization.
        unique_item_columns (list[str]): Columns that make up a unique item.
        ia_query (str | None): Interest area query for filtering rows.
        fixation_query (str | None): Fixation query for filtering rows.
        item_defining_columns (list[str]): Defines item for train-test split grouping (w/out level and paragraph).
        item_subject_column (str): Column that defines the item subject.
        repeated_reading_trial_column (str): Column that indicates if the item was repeated_reading_trial.
        question_ind_column (str): Column that indicates the question index.
        answer_order_column (str): Column that indicates the order of the answers.
        question_preview_column (str): Column that indicates if the item has a preview.
        groupby_columns (list[str]): Columns used for grouping data. Defined in __post_init__.

    Methods:
        __post_init__: Initializes the groupby_columns attribute based on the values of other attributes.
    """

    # Defines the test fold. +1 is also test. +2 is validation, rest (out of 10) are train.
    fold_index: int = 0

    # If True, overwrites the relevant TextDataSet even if it exists.
    overwrite_data: bool = False

    # Careful if change to False
    # * If set to False, the folds will be loaded according to the parameter `folds_folder_name` in the DataPathArgs
    defaultResplit_items_subjects: bool = True

    # column that defines the subject
    subject_column: str = Fields.SUBJECT_ID

    # column that defines an item. Equivalent to unique_item_columns concatenated and separated by "_"
    unique_item_column: str = "unique_paragraph_id"

    normalization_mode: NormalizationModes = NormalizationModes.ALL  #! Before changing, make sure eval has been updated to load actual config values and not default
    normalization_type: Scaler = Scaler.ROBUST_SCALER  #!  Before changing, make sure eval has been updated to load actual config values and not default

    # columns that make up a unique item
    unique_item_columns: list[str] = field(
        default_factory=lambda: [
            Fields.BATCH,
            Fields.ARTICLE_ID,
            Fields.LEVEL,
            Fields.PARAGRAPH_ID,
        ]
    )

    # interest area query for filtering rows
    ia_query: str | None = "practice_trial==0"

    # fixation query for filtering rows
    fixation_query: str | None = None

    ia_preprocessing_func_path: str = (
        "src.configs.data_args.default_report_preprocessing_func"
    )
    fixation_preprocessing_func_path: str = (
        "src.configs.data_args.default_report_preprocessing_func"
    )
    process_before_query: bool = True

    # defines item for train-test split grouping (w/out level and paragraph)
    item_defining_columns: list[str] = field(
        default_factory=lambda: [
            Fields.BATCH,
            Fields.ARTICLE_ID,
        ]
    )

    item_subject_column: str = Fields.LIST
    repeated_reading_trial_column: str = Fields.REREAD
    article_ind_column: str = Fields.ARTICLE_IND
    question_ind_column: str = Fields.Q_IND
    answer_order_column: str = Fields.ANSWERS_ORDER
    question_preview_column: str = Fields.HAS_PREVIEW
    abcd_answer_column: str = Fields.ABCD_ANSWER
    cs_has_two_questions_column: str = Fields.CS_HAS_TWO_QUESTIONS

    # Whether to double the test size for the test set (2 folds instead of 1)
    use_double_test_size = False

    # Whether to stratify the data based on the target variable
    stratify = True

    # Defined in __post_init__ below
    groupby_columns: list[str] = field(default_factory=list)

    def __post_init__(self):
        # Careful changing this, especially sub-trial (e.g. CS)! Target is added automatically later on.
        self.groupby_columns = (
            [self.answer_order_column]  # 0
            + self.unique_item_columns  # 1-4
            + [
                self.unique_item_column,  # 5
                self.subject_column,  # 6
                self.repeated_reading_trial_column,  # 7
                self.item_subject_column,  # 8
                self.question_ind_column,  # 9
                self.question_preview_column,  # 10
                self.abcd_answer_column,  # 11 # TODO assumes abcd answer is last in ETDataset ! not good..!
                # * self.question_condition_column,  # 11
                self.cs_has_two_questions_column,  # 12
            ]
        )


# ? CURRENT_FIX_INTEREST_AREA_INDEX=-1 is CURRENT_FIX_INTEREST_AREA_LABEL='.' as in they did not fixate on an interest area
@register_config(group=GROUP)
@dataclass
class NoReread(DataArgs):
    """
    A dataclass for storing configuration parameters for handling eye tracking data where repeated_reading_trial is False.

    Inherits all attributes from DataArgs and overrides `ia_query` and `fixation_query`.

    Attributes:
        ia_query (str): Interest area query for filtering rows where practice_trial is 0 and repeated_reading_trial is 0.
        fixation_query (str): Fixation query for filtering rows where practice_trial is 0, repeated_reading_trial is 0, and CURRENT_FIX_INTEREST_AREA_INDEX is greater than or equal to 0.
    """

    ia_query: str = "practice_trial==0 & repeated_reading_trial==0"
    fixation_query: str = "practice_trial==0 & repeated_reading_trial==0 & CURRENT_FIX_INTEREST_AREA_INDEX >= 0"


@register_config(group=GROUP)
@dataclass
class Hunting(DataArgs):
    """
    A dataclass for storing configuration parameters for handling eye tracking data where question_preview is True.

    Inherits all attributes from DataArgs and overrides `ia_query` and `fixation_query`.

    Attributes:
        ia_query (str): Interest area query for filtering rows where practice_trial is 0, repeated_reading_trial is 0, and question_preview is 1.
        fixation_query (str): Fixation query for filtering rows where practice_trial is 0, repeated_reading_trial is 0, CURRENT_FIX_INTEREST_AREA_INDEX is greater than or equal to 0, and question_preview is 1.
    """

    ia_query: str = (
        "practice_trial==0 & repeated_reading_trial==0 & question_preview==1"
    )
    fixation_query: str = (
        "practice_trial==0 & repeated_reading_trial==0 & "
        "CURRENT_FIX_INTEREST_AREA_INDEX >= 0 & question_preview==1"
    )


@register_config(group=GROUP)
@dataclass
class HuntingWithQuestionAugmentation(Hunting):
    def __post_init__(self):
        super().__post_init__()
        self.groupby_columns += [Fields.QUESTION_AUGMENTATION_IDX]


@register_config(group=GROUP)
@dataclass
class HuntingCoupledQuestions(DataArgs):
    """
    A dataclass for storing configuration parameters for handling eye tracking data where question_preview is True.

    Inherits all attributes from DataArgs and overrides `ia_query` and `fixation_query`.

    Attributes:
        ia_query (str): Interest area query for filtering rows where practice_trial is 0, repeated_reading_trial is 0, and question_preview is 1.
        fixation_query (str): Fixation query for filtering rows where practice_trial is 0, repeated_reading_trial is 0, CURRENT_FIX_INTEREST_AREA_INDEX is greater than or equal to 0, and question_preview is 1.
    """

    ia_query: str = "practice_trial==0 & repeated_reading_trial==0 & question_preview==1 & cs_has_two_questions==1"
    fixation_query: str = (
        "practice_trial==0 & repeated_reading_trial==0 & "
        "CURRENT_FIX_INTEREST_AREA_INDEX >= 0 & question_preview==1 & "
        "cs_has_two_questions==1"
    )


@register_config(group=GROUP)
@dataclass
class Gathering(DataArgs):
    """
    A dataclass for storing configuration parameters for handling eye tracking data where question_preview is False.

    Inherits all attributes from DataArgs and overrides `ia_query` and `fixation_query`.

    Attributes:
        ia_query (str): Interest area query for filtering rows where practice_trial is 0, repeated_reading_trial is 0, and question_preview is 0.
        fixation_query (str): Fixation query for filtering rows where practice_trial is 0, repeated_reading_trial is 0, CURRENT_FIX_INTEREST_AREA_INDEX is greater than or equal to 0, and question_preview is 0.
    """

    ia_query: str = "(practice_trial==0 & repeated_reading_trial==0 & question_preview==0)"  # & (participant_id != 'l31_388' | unique_paragraph_id != '3_1_Adv_4')"
    fixation_query: str = (
        "(practice_trial==0 & repeated_reading_trial==0 & "
        "CURRENT_FIX_INTEREST_AREA_INDEX >= 0 & question_preview==0)"  # & (participant_id != 'l31_388' | unique_paragraph_id != '3_1_Adv_4')"
    )


# ----------- Reread -----------------
@register_config(group=GROUP)
@dataclass
class RereadDataArgs(DataArgs):
    """
    A dataclass for storing
    """

    # In all reread related configs, we use the fold splitting that is stratified by reread!!!
    defaultResplit_items_subjects: bool = False


@register_config(group=GROUP)
@dataclass
class GatheringWReread(RereadDataArgs):
    """
    A dataclass for storing configuration parameters for handling eye tracking data where question_preview is False.

    Inherits all attributes from DataArgs and overrides `ia_query` and `fixation_query`.

    Attributes:
        ia_query (str): Interest area query for filtering rows where practice_trial is 0, repeated_reading_trial is 0 or 1, and question_preview is 0.
        fixation_query (str): Fixation query for filtering rows where practice_trial is 0, repeated_reading_trial is 0 or 1, CURRENT_FIX_INTEREST_AREA_INDEX is greater than or equal to 0, and question_preview is 0.
    """

    ia_query: str = "(practice_trial==0 & question_preview==0)"  # & (participant_id != 'l31_388' | unique_paragraph_id != '3_1_Adv_4')"
    fixation_query: str = (
        "(practice_trial==0 & "
        "CURRENT_FIX_INTEREST_AREA_INDEX >= 0 & question_preview==0)"  # & (participant_id != 'l31_388' | unique_paragraph_id != '3_1_Adv_4')"
    )


@register_config(group=GROUP)
@dataclass
class HuntingWReread(RereadDataArgs):
    """
    A dataclass for storing configuration parameters for handling eye tracking data where question_preview is False.

    Inherits all attributes from DataArgs and overrides `ia_query` and `fixation_query`.

    Attributes:
        ia_query (str): Interest area query for filtering rows where practice is 0, reread is 0 or 1, and question_preview is 0.
        fixation_query (str): Fixation query for filtering rows where practice is 0, reread is 0 or 1, CURRENT_FIX_INTEREST_AREA_INDEX is greater than or equal to 0, and question_preview is 0.
    """

    ia_query: str = "(practice_trial==0 & question_preview==1)"  # & (participant_id != 'l31_388' | unique_paragraph_id != '3_1_Adv_4')"
    fixation_query: str = (
        "(practice_trial==0 & "
        "CURRENT_FIX_INTEREST_AREA_INDEX >= 0 & question_preview==1)"  # & (participant_id != 'l31_388' | unique_paragraph_id != '3_1_Adv_4')"
    )


def transform_article_ind_binary_labels_(report: pd.DataFrame) -> pd.DataFrame:
    """
    Transforms the article index column to binary labels.

    Args:
        report (pd.DataFrame): The input DataFrame.

    Returns:
        pd.DataFrame: The DataFrame with transformed article index column.
    """
    report[Fields.ARTICLE_IND] = report[Fields.ARTICLE_IND].apply(
        lambda x: 1 if x == 12 else 0
    )
    return report


@register_config(group=GROUP)
@dataclass
class GatheringRereadOnly(RereadDataArgs):
    """
    A dataclass for storing configuration parameters for handling eye tracking data where question_preview is False.

    Inherits all attributes from DataArgs and overrides `ia_query` and `fixation_query`.

    Attributes:
        ia_query (str): Interest area query for filtering rows where practice_trial is 0, repeated_reading_trial is 1, and question_preview is 0.
        fixation_query (str): Fixation query for filtering rows where practice_trial is 0, repeated_reading_trial is 1, CURRENT_FIX_INTEREST_AREA_INDEX is greater than or equal to 0, and question_preview is 0.
    """

    ia_query: str = "(practice_trial==0 & repeated_reading_trial==1 & question_preview==0)"  # & (participant_id != 'l31_388' | unique_paragraph_id != '3_1_Adv_4')"
    fixation_query: str = (
        "(practice_trial==0 & repeated_reading_trial==1 & "
        "CURRENT_FIX_INTEREST_AREA_INDEX >= 0 & question_preview==0)"  # & (participant_id != 'l31_388' | unique_paragraph_id != '3_1_Adv_4')"
    )

    ia_preprocessing_func_path: str = (
        "src.configs.data_args.transform_article_ind_binary_labels_"
    )
    fixation_preprocessing_func_path: str = (
        "src.configs.data_args.transform_article_ind_binary_labels_"
    )
    process_before_query: bool = False


@register_config(group=GROUP)
@dataclass
class HuntingRereadOnly(RereadDataArgs):
    """
    A dataclass for storing
    configuration parameters for handling eye tracking data where question_preview is True.

    Inherits all attributes from DataArgs and overrides `ia_query` and `fixation_query`.

    Attributes:
        ia_query (str): Interest area query for filtering rows where practice_trial is 0, repeated_reading_trial is 1, and question_preview is 1.
        fixation_query (str): Fixation query for filtering rows where practice_trial is 0, repeated_reading_trial is 1, CURRENT_FIX_INTEREST_AREA_INDEX is greater than or equal to 0, and question_preview is 1.
    """

    ia_query: str = "(practice_trial==0 & repeated_reading_trial==1 & question_preview==1)"  # & (participant_id != 'l31_388' | unique_paragraph_id != '3_1_Adv_4')"
    fixation_query: str = (
        "(practice_trial==0 & repeated_reading_trial==1 & "
        "CURRENT_FIX_INTEREST_AREA_INDEX >= 0 & question_preview==1)"  # & (participant_id != 'l31_388' | unique_paragraph_id != '3_1_Adv_4')"
    )

    ia_preprocessing_func_path: str = (
        "src.configs.data_args.transform_article_ind_binary_labels_"
    )
    fixation_preprocessing_func_path: str = (
        "src.configs.data_args.transform_article_ind_binary_labels_"
    )
    process_before_query: bool = False


def leave_only_FR_trials_with_paired_RR_(report: pd.DataFrame) -> pd.DataFrame:
    """
    Leaves only first reading trials with paired repeated reading trials.

    Args:
        report (pd.DataFrame): The input DataFrame.

    Returns:
        pd.DataFrame: The DataFrame with only first reading trials that have paired repeated reading trials.
    """
    # get all the unique_value of ['participant_id', 'unique_paragraph_id'] such that if we group by them we get 2 unique values of reread
    # if we have 2 unique values of reread, then we have a FR trial with a paired RR trial
    paired_subj_paras = report[report["repeated_reading_trial"] == 1][
        ["participant_id", "unique_paragraph_id"]
    ].drop_duplicates()
    report = report.merge(
        paired_subj_paras, on=["participant_id", "unique_paragraph_id"], how="inner"
    )
    return report


@register_config(group=GROUP)
@dataclass
class GatheringWRereadPairedFrOnly(RereadDataArgs):
    """
    A dataclass for storing configuration parameters for handling eye tracking data where question_preview is False and no normalization is applied.

    Inherits all attributes from DataArgs and overrides `ia_query` and `fixation_query`.

    Attributes:
        ia_query (str): Interest area query for filtering rows where practice is 0, reread is 0 or 1, and question_preview is 0.
        fixation_query (str): Fixation query for filtering rows where practice is 0, reread is 0 or 1, CURRENT_FIX_INTEREST_AREA_INDEX is greater than or equal to 0, and question_preview is 0.
    """

    ia_query: str = "(practice_trial==0 & question_preview==0)"
    fixation_query: str = (
        "(practice_trial==0 & "
        "CURRENT_FIX_INTEREST_AREA_INDEX >= 0 & question_preview==0)"  # & (participant_id != 'l31_388' | unique_paragraph_id != '3_1_Adv_4')"
    )

    ia_preprocessing_func_path: str = (
        "src.configs.data_args.leave_only_FR_trials_with_paired_RR_"
    )
    fixation_preprocessing_func_path: str = (
        "src.configs.data_args.leave_only_FR_trials_with_paired_RR_"
    )


@register_config(group=GROUP)
@dataclass
class GatheringWRereadWSynthesizedOnestopPairedFrOnly(RereadDataArgs):
    """
    A dataclass for storing configuration parameters for handling eye tracking data where question_preview is False and no normalization is applied.

    Inherits all attributes from DataArgs and overrides `ia_query` and `fixation_query`.

    Attributes:
        ia_query (str): Interest area query for filtering rows where practice_trial is 0, repeated_reading_trial is 0 or 1, and question_preview is 0.
        fixation_query (str): Fixation query for filtering rows where practice_trial is 0, repeated_reading_trial is 0 or 1, CURRENT_FIX_INTEREST_AREA_INDEX is greater than or equal to 0, and question_preview is 0.
    """

    ia_query: str = "(practice_trial==0 & question_preview==0)"
    fixation_query: str = (
        "(practice_trial==0 & "
        "CURRENT_FIX_INTEREST_AREA_INDEX >= 0 & question_preview==0)"  # & (participant_id != 'l31_388' | unique_paragraph_id != '3_1_Adv_4')"
    )

    ia_preprocessing_func_path: str = (
        "src.configs.data_args.leave_only_FR_trials_with_paired_RR_"
    )
    fixation_preprocessing_func_path: str = (
        "src.configs.data_args.leave_only_FR_trials_with_paired_RR_"
    )

    def __post_init__(self):
        # first, do the default post init
        super().__post_init__()
        # then, add the synthesized onestop column
        self.groupby_columns += [Fields.SYNTHESIZED]


@register_config(group=GROUP)
@dataclass
class GatheringWRereadWSynthesizedEZPairedFrOnly(RereadDataArgs):
    """
    A dataclass for storing configuration parameters for handling eye tracking data where question_preview is False and no normalization is applied.

    Inherits all attributes from DataArgs and overrides `ia_query` and `fixation_query`.

    Attributes:
        ia_query (str): Interest area query for filtering rows where practice_trial is 0, repeated_reading_trial is 0 or 1, and question_preview is 0.
        fixation_query (str): Fixation query for filtering rows where practice_trial is 0, repeated_reading_trial is 0 or 1, CURRENT_FIX_INTEREST_AREA_INDEX is greater than or equal to 0, and question_preview is 0.
    """

    ia_query: str = "(practice_trial==0 & question_preview==0)"
    fixation_query: str = (
        "(practice_trial==0 & "
        "CURRENT_FIX_INTEREST_AREA_INDEX >= 0 & question_preview==0)"  # & (participant_id != 'l31_388' | unique_paragraph_id != '3_1_Adv_4')"
    )

    ia_preprocessing_func_path: str = (
        "src.configs.data_args.leave_only_FR_trials_with_paired_RR_"
    )
    fixation_preprocessing_func_path: str = (
        "src.configs.data_args.leave_only_FR_trials_with_paired_RR_"
    )

    def __post_init__(self):
        # first, do the default post init
        super().__post_init__()
        # then, add the synthesized onestop column
        self.groupby_columns += [Fields.SYNTHESIZED]


@register_config(group=GROUP)
@dataclass
class GatheringWRereadWSynthesizedEZRereadOnly(GatheringRereadOnly):
    """
    A dataclass for storing configuration parameters for handling eye tracking data where question_preview is False and no normalization is applied.

    Inherits all attributes from DataArgs and overrides `ia_query` and `fixation_query`.

    Attributes:
        ia_query (str): Interest area query for filtering rows where practice_trial is 0, repeated_reading_trial is 0 or 1, and question_preview is 0.
        fixation_query (str): Fixation query for filtering rows where practice_trial is 0, repeated_reading_trial is 0 or 1, CURRENT_FIX_INTEREST_AREA_INDEX is greater than or equal to 0, and question_preview is 0.
    """

    def __post_init__(self):
        # first, do the default post init
        super().__post_init__()
        # then, add the synthesized onestop column
        self.groupby_columns += [Fields.SYNTHESIZED]


@register_config(group=GROUP)
@dataclass
class HuntingWRereadPairedFrOnly(RereadDataArgs):
    """
    A dataclass for storing configuration parameters for handling eye tracking data where question_preview is False and no normalization is applied.

    Inherits all attributes from DataArgs and overrides `ia_query` and `fixation_query`.

    Attributes:
        ia_query (str): Interest area query for filtering rows where practice is 0, reread is 0 or 1, and question_preview is 0.
        fixation_query (str): Fixation query for filtering rows where practice is 0, reread is 0 or 1, CURRENT_FIX_INTEREST_AREA_INDEX is greater than or equal to 0, and question_preview is 0.
    """

    ia_query: str = "(practice_trial==0 & question_preview==1)"

    fixation_query: str = (
        "(practice_trial==0 & "
        "CURRENT_FIX_INTEREST_AREA_INDEX >= 0 & question_preview==1)"  # & (participant_id != 'l31_388' | unique_paragraph_id != '3_1_Adv_4')"
    )

    ia_preprocessing_func_path: str = (
        "src.configs.data_args.leave_only_FR_trials_with_paired_RR_"
    )
    fixation_preprocessing_func_path: str = (
        "src.configs.data_args.leave_only_FR_trials_with_paired_RR_"
    )


@register_config(group=GROUP)
@dataclass
class GatheringWRereadNoNorm(GatheringWReread):
    """
    A dataclass for storing configuration parameters for handling eye tracking data where question_preview is False and no normalization is applied.
    """

    normalization_mode = NormalizationModes.NONE


@register_config(group=GROUP)
@dataclass
class HuntingCSOnly(DataArgs):
    """
    A dataclass for storing configuration parameters for handling eye tracking data where question_preview is True and is_in_aspan is True.

    Inherits all attributes from DataArgs and overrides `ia_query` and `fixation_query`.

    Attributes:
        ia_query (str): Interest area query for filtering rows where practice_trial is 0, repeated_reading_trial is 0, question_preview is 1, and is_in_aspan is True.
        fixation_query (str): Fixation query for filtering rows where practice_trial is 0, repeated_reading_trial is 0, CURRENT_FIX_INTEREST_AREA_INDEX is greater than or equal to 0, question_preview is 1, and is_in_aspan is True.
    """

    ia_query: str = "practice_trial==0 & repeated_reading_trial==0 & question_preview==1 & is_in_aspan==True"
    fixation_query: str = (
        "practice_trial==0 & repeated_reading_trial==0 & CURRENT_FIX_INTEREST_AREA_INDEX >= 0 & "
        "question_preview==1  & is_in_aspan==True"
    )
