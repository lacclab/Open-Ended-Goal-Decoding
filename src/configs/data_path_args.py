"""Data path arguments for the eye tracking data."""

from dataclasses import dataclass
from pathlib import Path

from src.configs.constants import ConfigName
from src.configs.utils import register_config

GROUP = ConfigName.DATA_PATH


@dataclass
class DataPathArgs:
    """
    Data path arguments for the eye tracking data.
    """

    data_path: Path = Path(
        ""
    )  # Path to the data directory. Can be used specify a common path for all data files.
    ia_path: Path = ""  # Full path to the interest area report
    fixations_path: Path = ""  # Full path to the fixation report
    all_folds_folder: Path = Path("data")
    folds_folder_name: str = "folds"
    question_augmentations: bool = (
        False  # Whether to use the question augmentation or not
    )


@register_config(group=GROUP)
@dataclass
class onestop_v1(DataPathArgs):
    """
    OneStop v1 data.
    """

    def __post_init__(self) -> None:
        self.data_path = Path(
            "ln_shared_data/onestop/OneStop_v1_20250115/lacclab_processed"
        )
        self.ia_path = self.data_path / "ia_Paragraph.csv"
        self.fixations_path = self.data_path / "fixations_Paragraph.csv"


@register_config(group=GROUP)
@dataclass
class onestop_v1_with_question_augmentations(onestop_v1):
    """
    OneStop v1 data with question augmentations.
    """

    question_augmentations: bool = True

    def __post_init__(self) -> None:
        self.data_path = Path(
            "ln_shared_data/onestop/OneStop_v1_20250115/lacclab_processed"
        )
        self.ia_path = self.data_path / "ia_Paragraph_with_question_augmentation.csv"
        self.fixations_path = (
            self.data_path / "fixations_Paragraph_with_question_augmentation.csv"
        )


@register_config(group=GROUP)
@dataclass
class onestop_v1RereadStratified(DataPathArgs):
    """
    Rebased Question Prediction and Question_n_Condition Prediction
    Added 'question_label' and 'question_n_condition_label' columns in the data.
    :: question_label: 0 for the lonely question, 1 for the first question in the couple, 2 for the second question in the couple.
    :: question_n_condition_label: question_label if Hunting, 3 if Gathering.
    Removed 'q_condition' column from the data.
    """

    folds_folder_name: str = "folds_RereadStratified"

    def __post_init__(self) -> None:
        self.data_path = Path(
            "ln_shared_data/onestop/OneStop_v1_20250115/lacclab_processed"
        )
        self.ia_path = self.data_path / "ia_Paragraph.csv"
        self.fixations_path = self.data_path / "fixations_Paragraph.csv"


@register_config(group=GROUP)
@dataclass
class onestop_v1RereadStratifiedWSynthesizedOnestop(DataPathArgs):
    """
    Rebased Question Prediction and Question_n_Condition Prediction
    Added 'question_label' and 'question_n_condition_label' columns in the data.
    :: question_label: 0 for the lonely question, 1 for the first question in the couple, 2 for the second question in the couple.
    :: question_n_condition_label: question_label if Hunting, 3 if Gathering.
    Removed 'q_condition' column from the data.
    """

    folds_folder_name: str = "folds_RereadStratified"

    def __post_init__(self) -> None:
        self.data_path = Path(
            "ln_shared_data/onestop/OneStop_v1_202501/lacclab_processed"
        )
        self.ia_path = self.data_path / "ia_Paragraph_with_onestop_synthesized.csv"
        self.fixations_path = self.data_path / "fixations_Paragraph.csv"


@register_config(group=GROUP)
@dataclass
class onestop_v1RereadStratifiedWSynthesizedEZ(DataPathArgs):
    folds_folder_name: str = "folds_RereadStratified"

    def __post_init__(self) -> None:
        self.data_path = Path(
            "ln_shared_data/onestop/OneStop_v1_20250115/lacclab_processed"  #! Because I didn't have writing permissions to 15
        )
        self.ia_path = (
            self.data_path / "ia_Paragraph_with_ezreader_n1000_20250128.feather"
        )
        self.fixations_path = (
            self.data_path / "fixations_Paragraph_with_ezreader_n1000_20250129.feather"
        )
