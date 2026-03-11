"""This module contains the dataset classes for the project."""

import ast
import itertools
import pickle
import warnings
from functools import partial
from pathlib import Path
from typing import Callable, Literal, Optional, Tuple, Union

import numpy as np
import torch
from scipy.stats import skew
from sklearn.exceptions import NotFittedError
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from sklearn.utils.validation import check_is_fitted
from statsmodels.formula.api import ols
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset as TorchDataset
from torch.utils.data import TensorDataset as TorchTensorDataset
from tqdm import tqdm

import wandb
from src.configs.constants import (
    MAX_SCANPATH_LENGTH,
    NUM_ANSWERS,
    NUM_QUESTION_AUGMENTATIONS,
    NUM_QUESTIONS,
    SCANPATH_PADDING_VAL,
    DataRepresentation,
    Fields,
    ItemLevelFeaturesModes,
    ModelNames,
    NormalizationModes,
    PredMode,
    groupby_mappings,
    gsf_features,
)
from src.configs.main_config import Args
from src.configs.model_args.base_model_args import DLModelArgs, MLModelArgs
from src.configs.tasks import GroupedPredCfg
from src.TextDataSet import TextDataSet

warnings.simplefilter(action="ignore", category=FutureWarning)
import pandas as pd  # noqa: E402

try:
    import swifter  # noqa: F401
except ImportError:
    "swifter not installed. Install with pip install swifter[groupby]"


class ETDataset(TorchDataset):
    """
    A PyTorch dataset for eye movement features.

    Args:
        cfg (Args): The configuration object.
        ia_data (pd.DataFrame): The IA data.
        fixation_data (Union[pd.DataFrame, None]): The fixation data.
        text_data (TextDataSet): The text data.
        ia_scaler (Union[MinMaxScaler, RobustScaler, StandardScaler]): The scaler for the IA features.
        fixation_scaler (Union[MinMaxScaler, RobustScaler, StandardScaler, None]): The scaler for the fixation features.
        trial_features_scaler (Union[MinMaxScaler, RobustScaler, StandardScaler, None]): The scaler for the trial features.
        regime_name (str, optional): The regime name. Defaults to "".
        set_name (str, optional): The set name. Defaults to "".
    """

    def __init__(
        self,
        cfg: Args,
        ia_data: pd.DataFrame,
        fixation_data: Union[pd.DataFrame, None],
        text_data: TextDataSet,
        ia_scaler: Union[MinMaxScaler, RobustScaler, StandardScaler],
        fixation_scaler: Union[MinMaxScaler, RobustScaler, StandardScaler, None],
        trial_features_scaler: Union[MinMaxScaler, RobustScaler, StandardScaler, None],
        regime_name: str = "",
        set_name: str = "",
    ):
        # Experiments Variables
        if True:
            self.experiment_var_fixations_to_use_percentage = (
                cfg.model.experiment_var_fixations_to_use_percentage
            )
            self.max_scanpath_len = int(
                MAX_SCANPATH_LENGTH * self.experiment_var_fixations_to_use_percentage
            )
        # ---------------------------------------------------------------------

        self.set_name = set_name
        self.ia_features = cfg.model.ia_features
        self.fixation_features = (
            (
                cfg.model.fixation_features
                + cfg.model.ia_features_to_add_to_fixation_data
            )
            if fixation_data is not None
            else []
        )
        self.ia_categorical_features = cfg.model.ia_categorical_features

        self.target_column = cfg.model.prediction_config.target_column
        self.normalize = cfg.data.normalization_mode
        if self.normalize == NormalizationModes.NONE:
            print("Not normalizing features")
        else:
            print(f"Normalizing features using {self.normalize} normalization")
        self.model_name = cfg.model.model_params.model_name
        self.prediction_mode = cfg.model.prediction_config.prediction_mode
        self.prediction_config = cfg.model.prediction_config
        self.concat_or_duplicate = cfg.model.model_params.concat_or_duplicate
        self.compute_trial_level_features = cfg.model.compute_trial_level_features
        self.max_seq_len = cfg.model.max_seq_len
        self.max_eye_len = cfg.model.max_eye_len
        self.prepend_eye_data = cfg.model.model_params.prepend_eye_data

        self.n_tokens = len(text_data.tokenizer)
        self.eye_token_id = text_data.eye_token_id
        self.sep_token_id = text_data.tokenizer.sep_token_id
        self.max_tokens_in_word = 9  # TODO push up to config
        self.max_q_len = 100  # TODO push up to config and TODO reduce more
        self.print_first_nan_occurrences = True
        self.labels_after_trial_grouping = False  # relevant to the case of grouping trials for a single prediction (ETDatasetGroupedTrials)

        self.question_augmentations = cfg.data_path.question_augmentations
        self.n_duplicates = self.get_n_duplicates()

        self.item_level_features_modes = (
            cfg.model.model_params.item_level_features_modes
        )

        self.data_name = cfg.data.__class__.__name__
        self.folds_folder_name = cfg.data_path.folds_folder_name
        # Extract the relevant columns from the input data.
        self.trial_groupby_columns = cfg.data.groupby_columns
        print(f"{self.trial_groupby_columns=}")
        raw_ia_data = ia_data[
            list(set(self.trial_groupby_columns + self.ia_features))
        ].copy()

        if cfg.model.compute_trial_level_features:
            raw_ia_data = add_missing_features(
                raw_ia_data, self.trial_groupby_columns, mode="ia"
            )

        if nan_cols := raw_ia_data.columns[raw_ia_data.isna().any()].tolist():
            print(f"There are columns with NaN values: {nan_cols}!!!")
        self.grouped_ia_data = raw_ia_data.groupby(self.trial_groupby_columns)
        self.ordered_key_list = list(self.grouped_ia_data.groups)

        if self.normalize:
            self.ia_scaler = self.fit_scaler_if_not_fitted(
                ia_scaler, raw_ia_data, self.ia_features
            )

        self.abcd_labels = self.extract_labels()
        self.count_and_log_labels(  # Currently this doesn't return anything. Ordered and unordered labels can be returned through here if needed.
            labels=self.abcd_labels,
            regime_name=regime_name,
            ia_data=ia_data,
            trial_groupby_columns=self.trial_groupby_columns,
            set_name=self.set_name,
        )

        assert isinstance(cfg.data.ia_query, str)

        if fixation_data is not None:
            raw_fixation_scanpath_ia_labels = fixation_data[
                self.trial_groupby_columns + [Fields.FIXATION_REPORT_IA_ID_COL_NAME]
            ]
            raw_fixation_data = fixation_data[
                list(set(self.trial_groupby_columns + self.fixation_features))
            ].copy()
            self.grouped_fixation_data = raw_fixation_data.groupby(
                self.trial_groupby_columns
            )

            self.grouped_raw_fixation_scanpath_ia_labels = (
                raw_fixation_scanpath_ia_labels.groupby(self.trial_groupby_columns)
            )

            if self.normalize and fixation_scaler is not None:
                self.fixation_scaler = self.fit_scaler_if_not_fitted(
                    scaler=fixation_scaler,
                    raw_data=raw_fixation_data,
                    feature_columns=self.fixation_features,
                )
        else:
            self.grouped_fixation_data = None
            raw_fixation_data = None

        self.trial_level_features_identifier = (
            self.create_trial_level_features_identifier(
                use_fix_rep=fixation_data is not None
            )
        )
        self.features_identifier = self.create_features_identifier(
            model_cfg=cfg.model,
            trial_level_features_identifier=self.trial_level_features_identifier,
        )  # TODO changing the query or possibly other features could break this

        if cfg.model.compute_trial_level_features:
            self.trial_level_features, self.trial_level_feature_names = (
                self.compute_trial_level_features_func(
                    raw_fixation_data=raw_fixation_data,
                    raw_ia_data=raw_ia_data,
                    trial_groupby_columns=self.trial_groupby_columns,
                    regime_name=regime_name,
                    set_name=self.set_name,
                    fold_index=cfg.data.fold_index,
                    overwrite_data=cfg.data.overwrite_data,
                )
            )

            if self.normalize and trial_features_scaler is not None:
                self.trial_level_scaler = self.fit_scaler_if_not_fitted(
                    scaler=trial_features_scaler,
                    raw_data=self.trial_level_features,
                    feature_columns=self.trial_level_features.columns.to_list(),
                )

        features_dir = Path(
            "data/interim/features/"
            + self.features_identifier
            + f"/fold={self.folds_folder_name}_{cfg.data.fold_index}/"
        )
        features_filename = f"{regime_name}_{self.set_name}.pkl"

        self.features, self.labels = self.cache_or_load_feature(
            cache_dir_path=features_dir,
            cache_filename=features_filename,
            overwrite_feature=cfg.data.overwrite_data,
            create_feature_func=self.convert_examples_to_features,
            create_feature_func_args=dict(
                text_data=text_data,
                use_eyes_only=cfg.model.prediction_config.use_eyes_only,
            ),
        )

    def compute_trial_level_features_func(
        self,
        raw_fixation_data: pd.DataFrame | None,
        raw_ia_data: pd.DataFrame,
        trial_groupby_columns: list[str],
        regime_name: str,
        set_name: str,
        fold_index: int,
        overwrite_data: bool,
    ):
        """
        Compute trial-level features for the dataset.

        Args:
            raw_fixation_data (pd.DataFrame | None): The raw fixation data.
            raw_ia_data (pd.DataFrame): The raw IA data.
            trial_groupby_columns (list[str]): The columns to group by for trials.
            regime_name (str): The regime name.
            set_name (str): The set name.
            fold_index (int): The fold index.
            overwrite_data (bool): Whether to overwrite existing data.

        Returns:
            tuple: A tuple containing the trial-level features and their names.
        """
        if (
            raw_fixation_data is not None
        ):  #! Consider adding this (fixation_data being None to the features identifier)
            raw_fixation_data = add_missing_features(
                raw_fixation_data, trial_groupby_columns, mode="fixation"
            )

        trial_level_features_dir = Path(
            "data/interim/trial_level_features/"
            + self.trial_level_features_identifier
            + f"/fold={self.folds_folder_name}_{fold_index}/"
        )
        trial_level_features_filename = f"{regime_name}_{set_name}.pkl"
        trial_level_features = self.cache_or_load_feature(
            cache_dir_path=trial_level_features_dir,
            cache_filename=trial_level_features_filename,
            overwrite_feature=overwrite_data,
            create_feature_func=self.compute_trial_level_features_parallel,
            create_feature_func_args=dict(
                raw_fixation_data=raw_fixation_data,
                raw_ia_data=raw_ia_data,
                trial_groupby_columns=trial_groupby_columns,
            ),
        )

        if isinstance(trial_level_features, pd.DataFrame):
            trial_feature_names = trial_level_features.columns.to_list()
        else:
            # ? This is relevant to all trial level features which were cached before we cached the features with names
            trial_feature_names = None

        return trial_level_features, trial_feature_names

    @staticmethod
    def cache_or_load_feature(
        cache_dir_path: Path,
        cache_filename: str,
        overwrite_feature: bool,
        create_feature_func: Callable,
        create_feature_func_args: dict,
    ) -> Union[
        np.ndarray,
        pd.DataFrame,
        torch.utils.data.dataset.TensorDataset,
        Tuple[torch.utils.data.dataset.TensorDataset, torch.Tensor],
    ]:
        """
        Cache or load a feature from disk.

        Args:
            cache_dir_path (Path): The directory path for caching.
            cache_filename (str): The filename for caching.
            overwrite_feature (bool): Whether to overwrite existing feature.
            create_feature_func (Callable): The function to create the feature.
            create_feature_func_args (dict): The arguments for the feature creation function.

        Returns:
            Union[np.ndarray, pd.DataFrame, torch.utils.data.dataset.TensorDataset, Tuple[torch.utils.data.dataset.TensorDataset, torch.Tensor]]:
            The cached or loaded feature.
        """
        cache_file_path = cache_dir_path / cache_filename
        if overwrite_feature or not cache_file_path.exists():
            cache_dir_path.mkdir(parents=True, exist_ok=True)
            print(f"Caching features to {cache_file_path}")
            feature = create_feature_func(**create_feature_func_args)
            with open(cache_file_path, "wb") as f:
                pickle.dump(
                    feature, f
                )  # TODO can be problematic if running on multiple GPUs and saving the same file
        else:
            print(f"Loading features from {cache_file_path}")
            with open(cache_file_path, "rb") as f:
                feature = pickle.load(f)
                if type(feature) not in [
                    np.ndarray,
                    pd.DataFrame,
                    torch.utils.data.dataset.TensorDataset,
                    tuple,
                ]:
                    raise ValueError(
                        "Feature is not a numpy array / pytorch tensor / pandas dataframe"
                    )

        return feature

    def fit_scaler_if_not_fitted(
        self,
        scaler: Union[MinMaxScaler, RobustScaler, StandardScaler],
        raw_data: pd.DataFrame,
        feature_columns: Optional[list[str]] = None,
    ) -> Union[MinMaxScaler, RobustScaler, StandardScaler]:
        """
        Fit a scaler if it is not already fitted.

        Args:
            scaler (Union[MinMaxScaler, RobustScaler, StandardScaler]): The scaler to fit.
            raw_data (pd.DataFrame): The raw data to fit the scaler on.
            feature_columns (Optional[list[str]], optional): The feature columns to use. Defaults to None.

        Returns:
            Union[MinMaxScaler, RobustScaler, StandardScaler]: The fitted scaler.
        """
        try:
            check_is_fitted(scaler)
        except NotFittedError:
            if self.set_name != "train":
                raise ValueError(
                    f"Scaler {scaler} is not fitted and set_name is not 'train'."
                )
            if not feature_columns:
                feature_columns = raw_data.columns.to_list()
            non_numeric = raw_data[feature_columns].select_dtypes(
                exclude=["number", "bool"]
            )
            if not non_numeric.empty:
                warnings.warn(
                    f"{non_numeric.columns.tolist()} are non-numeric and thus not normalized."
                )
            numeric_only_df = raw_data[feature_columns].drop(
                columns=self.ia_categorical_features, errors="ignore"
            )
            # numeric_data = numeric_only_df.values
            scaler.fit(numeric_only_df)
            print(f"Fitted {scaler} on {numeric_only_df.columns}")
        return scaler

    def get_n_duplicates(self) -> Literal[1, 2, 3, 4, 6]:
        """
        Get the number of duplicates based on the prediction mode and data representation.

        Returns:
            Literal[1, 2, 3, 4, 6]: The number of duplicates.
        """
        if self.prediction_mode in (
            PredMode.CHOSEN_ANSWER,
            PredMode.CORRECT_ANSWER,
        ):
            if self.concat_or_duplicate == DataRepresentation.CONCAT:
                n_duplicates = 1
            elif self.concat_or_duplicate == DataRepresentation.DUPLICATE:
                n_duplicates = NUM_ANSWERS  # TODO consider replacing with len(self.class_names) or similar
            else:
                raise ValueError(
                    f"Invalid value for CONCAT_OR_DUPLICATE: {self.concat_or_duplicate}"
                )

        elif self.prediction_mode in [
            PredMode.QUESTION_LABEL,
            PredMode.IS_LONELY_QUESTION,
        ]:
            if self.concat_or_duplicate == DataRepresentation.CONCAT:
                n_duplicates = 1
            elif self.concat_or_duplicate == DataRepresentation.DUPLICATE:
                n_duplicates = NUM_QUESTIONS
                if self.question_augmentations:
                    n_duplicates += NUM_QUESTION_AUGMENTATIONS
            else:
                raise ValueError(
                    f"Invalid value for CONCAT_OR_DUPLICATE: {self.concat_or_duplicate}"
                )
        elif self.prediction_mode in [PredMode.SAME_CS_QUESTION]:
            if self.concat_or_duplicate == DataRepresentation.CONCAT:
                raise NotImplementedError(
                    f"{PredMode.SAME_CS_QUESTION} not implemented for CONCAT"
                )
            elif self.concat_or_duplicate == DataRepresentation.DUPLICATE:
                n_duplicates = NUM_QUESTIONS - 1  # -1 for the lonely question
            else:
                raise ValueError(
                    f"Invalid value for CONCAT_OR_DUPLICATE: {self.concat_or_duplicate}"
                )
        elif self.prediction_mode == PredMode.QUESTION_n_CONDITION:
            if self.concat_or_duplicate == DataRepresentation.CONCAT:
                n_duplicates = 1
            elif self.concat_or_duplicate == DataRepresentation.DUPLICATE:
                n_duplicates = NUM_QUESTIONS + 1  # +1 for the null question
            else:
                raise ValueError(
                    f"Invalid value for CONCAT_OR_DUPLICATE: {self.concat_or_duplicate}"
                )

        elif self.prediction_mode in (
            PredMode.CONDITION,
            PredMode.IS_CORRECT,
            PredMode.REREAD,
            PredMode.REREAD_CONSEC,
            PredMode.PAIRED_BINARY_REREAD,
            PredMode.PAIRED_CONSEC_REREAD,
            PredMode.PAIRED_BINARY_SYNTHESIS_REREAD,
            PredMode.PAIRED_CONSEC_SYNTHESIS_REREAD,
        ):
            n_duplicates = 1
        else:
            raise ValueError(
                f"Invalid value for PREDICTION_MODE: {self.prediction_mode}"
            )
        print(
            f"Prediction Mode: {self.prediction_mode}, \
              Concat or Duplicate: {self.concat_or_duplicate}, \
              Number of Duplicates: {n_duplicates}"
        )
        return n_duplicates

    def extract_labels(self):
        """
        Extract labels from the ordered key list.

        Returns:
            list: The extracted labels.
        """
        labels = [
            key_[-1]  # type: ignore
            for key_ in self.ordered_key_list  # TODO changed to -1 for IsCorrect, was -2 for abcd_answer_column!
        ]
        return labels

    def count_and_log_labels(
        self, labels, regime_name, ia_data, trial_groupby_columns, set_name
    ):
        """
        Count and log labels for the dataset.

        Args:
            labels (list): The labels to count and log.
            regime_name (str): The regime name.
            ia_data (pd.DataFrame): The IA data.
            trial_groupby_columns (list[str]): The columns to group by for trials.
            set_name (str): The set name.

        Returns:
            tuple: A tuple containing the unordered and ordered label counts.
        """
        if (
            isinstance(self.prediction_config, GroupedPredCfg)
            and not self.labels_after_trial_grouping
        ):
            print("Prediction mode is grouped --> not logging labels before grouping")

        # Assumes that the last element in the key is the label
        # Save for sampler # TODO what is -2 (abcd_answer_column) and -1 (label)? Mention here!!!
        unordered_label_counts = self.organize_label_counts(
            labels, label_names=regime_name
        )
        if self.prediction_mode in (PredMode.CHOSEN_ANSWER,):
            abcd_answer = ia_data.drop_duplicates(
                subset=trial_groupby_columns
            ).abcd_answer  # TODO use self.abcd_labels instead?
            ordered_label_counts = self.organize_label_counts(
                abcd_answer, label_names=regime_name
            )
        elif self.prediction_mode == PredMode.CORRECT_ANSWER:
            # TODO Not tested
            correct_answer = ia_data.drop_duplicates(
                subset=trial_groupby_columns
            ).correct_answer
            ordered_label_counts = self.organize_label_counts(
                correct_answer, label_names=regime_name
            )
        elif self.prediction_mode in (
            PredMode.QUESTION_LABEL,
            PredMode.QUESTION_n_CONDITION,
            PredMode.IS_LONELY_QUESTION,
            PredMode.SAME_CS_QUESTION,
        ):
            ordered_label_counts = unordered_label_counts  # TODO order?
        elif self.prediction_mode in (
            PredMode.CONDITION,
            PredMode.IS_CORRECT,
            PredMode.REREAD,
            PredMode.REREAD_CONSEC,
            PredMode.PAIRED_BINARY_REREAD,
            PredMode.PAIRED_CONSEC_REREAD,
            PredMode.PAIRED_BINARY_SYNTHESIS_REREAD,
            PredMode.PAIRED_CONSEC_SYNTHESIS_REREAD,
        ):
            ordered_label_counts = unordered_label_counts
        else:
            raise ValueError(
                f"Invalid value for PREDICTION_MODE: {self.prediction_mode}"
            )

        print(f"{regime_name=} {set_name=}")
        print(f"Unordered label counts:\n{unordered_label_counts}")
        print(f"Ordered label counts:\n{ordered_label_counts}")
        if wandb.run:
            wandb.run.log(
                {
                    f"unordered_label_counts/{regime_name}": wandb.Table(
                        dataframe=unordered_label_counts
                    ),
                    f"ordered_label_counts/{regime_name}": wandb.Table(
                        dataframe=ordered_label_counts
                    ),
                }
            )

        return unordered_label_counts, ordered_label_counts

    @staticmethod
    def organize_label_counts(labels, label_names: str) -> pd.DataFrame:
        """
        Organize label counts into a DataFrame.

        Args:
            labels (list): The labels to organize.
            label_names (str): The label names.

        Returns:
            pd.DataFrame: The organized label counts.
        """
        label_counts = np.unique(labels, return_counts=True)
        label_counts = pd.DataFrame(label_counts, index=["label", "count"]).T
        label_counts["percent"] = (
            label_counts["count"] / label_counts["count"].sum() * 100
        )

        label_counts["percent"] = label_counts["percent"].astype(float).round(2)
        label_counts.attrs["name"] = label_names
        return label_counts

    def __len__(self) -> int:
        """
        Get the number of unique groups in the dataset.

        Returns:
            int: The number of unique groups in the dataset.
        """
        return len(self.grouped_ia_data.groups)

    def __getitem__(self, idx):
        """
        Get an item from the dataset.

        Args:
            idx (int): The index of the item.

        Returns:
            tuple: A tuple containing the features, labels, ordered key list, and trial groupby columns.
        """
        return (
            self.features[idx],
            self.labels[idx],
            self.ordered_key_list[idx],
            self.trial_groupby_columns,
        )

    def convert_examples_to_fixation_features(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Convert the examples in the dataset to fixation features.

        Returns:
            tuple: A tuple containing the fixation features, pads, scanpath, and scanpath pads.
        """
        fixation_list = []
        pads_list = []
        scanpath_list = []
        scanpath_pads_list = []
        for idx in tqdm(range(len(self.ordered_key_list))):
            # Get the data group associated with the given index.
            grouped_data_key = self.ordered_key_list[idx]
            trial = self.grouped_fixation_data.get_group(grouped_data_key).copy()  # type: ignore

            scanpath = self.grouped_raw_fixation_scanpath_ia_labels[
                Fields.FIXATION_REPORT_IA_ID_COL_NAME
            ].get_group(grouped_data_key)

            fixation = trial[self.fixation_features].drop(
                columns=self.ia_categorical_features, errors="ignore"
            )

            if self.print_first_nan_occurrences:
                if fixation.columns[fixation.isna().any()].tolist():
                    warnings.warn(
                        f"{fixation.columns[fixation.isna().any()].tolist()}. Ffiling and bfilling."
                    )
                self.print_first_nan_occurrences = False
            fixation = fixation.ffill().bfill()

            if self.normalize:
                fixation = self.normalize_features(
                    fixation, normalize=self.normalize, mode="fixation"
                )

            if self.compute_trial_level_features:
                # concat back the "is_content_word" and "ptb_pos" columns from trial
                fixation = np.concatenate(
                    (
                        fixation,
                        trial[["is_content_word", "ptb_pos"]].to_numpy(),
                    ),  #! Order matters here!
                    axis=1,
                )

            # cut fixation and scanpath using experiment_var_fixations_to_use_percentage
            fixation = fixation[
                : max(
                    int(
                        len(fixation) * self.experiment_var_fixations_to_use_percentage
                    ),
                    2,
                )
            ]
            scanpath = scanpath[
                : max(
                    int(
                        len(scanpath) * self.experiment_var_fixations_to_use_percentage
                    ),
                    2,
                )
            ]

            pad_length = self.max_scanpath_len - len(fixation)
            fixation_dim = fixation.shape[1]

            fixation_padding = np.zeros((pad_length, fixation_dim))
            fixation = np.concatenate((fixation, fixation_padding))
            # pad the scanpath with -1
            scanpath_padding = np.full(pad_length, SCANPATH_PADDING_VAL)
            scanpath = np.concatenate((scanpath, scanpath_padding))

            if self.n_duplicates > 1:
                fixation = np.repeat(fixation[np.newaxis, :], self.n_duplicates, axis=0)
                scanpath = np.repeat(scanpath[np.newaxis, :], self.n_duplicates, axis=0)

            fixation_list.append(fixation)
            pads_list.append(pad_length)
            scanpath_list.append(scanpath)
            scanpath_pads_list.append(pad_length)

        return (
            torch.tensor(np.array(fixation_list), dtype=torch.float32),
            torch.tensor(pads_list, dtype=torch.long),
            torch.tensor(np.array(scanpath_list), dtype=torch.long),
            torch.tensor(scanpath_pads_list, dtype=torch.long),
        )

    def determine_answer_map(self, trial_info, questions_order):
        """
        Determine the answer map based on the prediction mode.

        Args:
            trial_info (pd.Series): The trial information.
            questions_order (list[int]): The order of the questions.

        Returns:
            list[int]: The answer map.
        """
        if self.prediction_mode in (
            PredMode.CHOSEN_ANSWER,
            PredMode.CORRECT_ANSWER,
        ):
            answer_map = trial_info[Fields.ANSWERS_ORDER]
            answer_map = [int(x) for x in ast.literal_eval(answer_map)]

        elif self.prediction_mode in (
            PredMode.QUESTION_LABEL,
            PredMode.QUESTION_n_CONDITION,
            PredMode.SAME_CS_QUESTION,
            PredMode.IS_LONELY_QUESTION,
        ):
            answer_map = questions_order.tolist()

        elif self.prediction_mode in (
            PredMode.CONDITION,
            PredMode.IS_CORRECT,
            PredMode.REREAD,
            PredMode.REREAD_CONSEC,
            PredMode.PAIRED_BINARY_REREAD,
            PredMode.PAIRED_CONSEC_REREAD,
            PredMode.PAIRED_BINARY_SYNTHESIS_REREAD,
            PredMode.PAIRED_CONSEC_SYNTHESIS_REREAD,
        ):
            answer_map = []
        else:
            raise ValueError(
                f"Invalid value for PREDICTION_MODE: {self.prediction_mode}"
            )
        return answer_map

    def group_to_length(
        self,
        lst: list[int],
        col_pad_to_len: int,
        row_pad_to_len: int,
        inv_list_to_token_word_attn_mask: bool = False,
    ) -> torch.Tensor:
        """
        Pad a list of values to a predefined length.

        Example: [1, 1, 1, 2, 2, 3, 3, 3, 3] -> [tensor([[0, 1, 2, -1], [3, 4, -1, -1], [5, 6, 7, 8]])]
        Three words, first word has 3 tokens, second word has 2 tokens, third word has 4 tokens.
        Input list assumed to be sorted.
        Used to represent token to word mapping.
        I.e., in input, each token (index in lst) is mapped to a word index (value in lst),
        in output each word index (row) is mapped to a token index (values in row).

        Args:
            lst (list): The list of values to pad.
            col_pad_to_len (int): The length to pad to number of cols.
            row_pad_to_len (int): The length to pad to number of rows.
            inv_list_to_token_word_attn_mask (bool, optional): Whether to convert the list to a token-word attention mask. Defaults to False.

        Returns:
            torch.Tensor: A tensor containing the padded values.
        """
        # Group the list by the values, and convert to a tensor
        # Example: [1, 1, 1, 2, 2, 3, 3, 3, 3] -> [tensor([0, 1, 2]), tensor([3, 4]), tensor([5, 6, 7, 8])
        grouped_lst = [
            torch.tensor(data=list(group))
            for _, group in itertools.groupby(
                iterable=range(len(lst)), key=lambda x: lst[x]
            )
        ]

        if inv_list_to_token_word_attn_mask:
            """[1, 1, 1, 2, 2, 3, 3, 3, 3] -> [tensor([0, 1, 2]), tensor([3, 4]), tensor([5, 6, 7, 8])
                Before attending previous and next word:
                [[1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
                 [1, 0, 0, 0, 1, 1, 0, 0, 0, 0],
                 [1, 0, 0, 0, 0, 0, 1, 1, 1, 1],
                 [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                 ...
                 [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]

                 After attending previous and next word:
                [[1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
                 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                 [1, 0, 0, 0, 1, 1, 1, 1, 1, 1],
                 [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                 ...
                 [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]
            Note: the first column is used to attend to the [CLS] token.
            """
            size = self.max_seq_len  # TODO: Can be reduced to maximal num of *words* in a paragraph (not tokens)
            matrix = torch.zeros(size + 1, size)
            for i, row in enumerate(grouped_lst):
                matrix[i, 0] = 1
                matrix[i, row + 1] = 1
                # Add attention to the previous and next word
                if i > 0:
                    matrix[i, grouped_lst[i - 1] + 1] = 1
                if i < len(grouped_lst) - 1:
                    matrix[i, grouped_lst[i + 1] + 1] = 1
            return matrix

        current_max_tokens_in_word = max(len(group) for group in grouped_lst)
        if current_max_tokens_in_word > self.actual_max_tokens_in_word:
            self.actual_max_tokens_in_word = current_max_tokens_in_word

        # Add padding
        padded_tensor = pad_sequence(
            sequences=grouped_lst, batch_first=True, padding_value=-2
        )
        # Example: [tensor([0, 1, 2]), tensor([3, 4]), tensor([5, 6, 7, 8])] -> [tensor([[0, 1, 2, -1], [3, 4, -1, -1], [5, 6, 7, 8]])]

        num_padding_cols = max(0, col_pad_to_len - padded_tensor.size(dim=1))
        padding = torch.full(
            size=(padded_tensor.size(dim=0), num_padding_cols), fill_value=-2
        )
        padded_tensor = torch.cat(tensors=(padded_tensor, padding), dim=1)

        # Calculate the number of rows needed to reach the predefined length
        num_padding_rows = max(0, row_pad_to_len - padded_tensor.size(dim=0))

        # Create a tensor of padding values
        padding = torch.full(
            size=(num_padding_rows, padded_tensor.size(dim=1)), fill_value=-2
        )

        # Concatenate the padding to the padded_tensor
        padded_tensor = torch.cat(tensors=(padded_tensor, padding), dim=0)
        padded_tensor += 1
        return padded_tensor

    def convert_examples_to_features(
        self, text_data: TextDataSet, use_eyes_only: bool
    ) -> tuple[TorchDataset, torch.Tensor]:
        """
        Convert the examples in the dataset to features.

        Args:
            text_data (TextDataSet): The text data.
            use_eyes_only (bool): Whether to use only eye data.

        Returns:
            TorchDataset: The converted features.
        """

        if self.compute_trial_level_features:
            trial_level_features_list = []
            for idx in tqdm(range(len(self.ordered_key_list))):
                # Get the data group associated with the given index.
                grouped_data_key = self.ordered_key_list[idx]
                trial_features = self.trial_level_features.loc[grouped_data_key]  # type: ignore
                if self.normalize:
                    trial_features = self.normalize_features(
                        trial_features, normalize=self.normalize, mode="trial_level"
                    )
                trial_level_features_list.append(trial_features)

            trial_level_features_tensor = (
                torch.tensor(np.array(trial_level_features_list), dtype=torch.float32)
                if trial_level_features_list
                else torch.empty((len(self.ordered_key_list),))
            )
        else:
            trial_level_features_tensor = torch.empty((len(self.ordered_key_list),))

        if self.grouped_fixation_data is not None:
            (
                fixation_tensor,
                fixation_pads_tensor,
                scanpath_tensor,
                scanpath_pads_tensor,
            ) = self.convert_examples_to_fixation_features()
        else:
            fixation_tensor = torch.empty((len(self.ordered_key_list),))
            fixation_pads_tensor = torch.empty((len(self.ordered_key_list),))
            scanpath_tensor = torch.empty((len(self.ordered_key_list),))
            scanpath_pads_tensor = torch.empty((len(self.ordered_key_list),))

        input_ids_list = []
        input_masks_list = []
        labels_list = []
        eyes_list = []
        answer_mappings = []
        p_input_ids_list = []
        p_input_masks_list = []
        inversions_lists = []
        inversions_lists_pads = []
        grouped_inversions = []
        question_ids_list = []
        question_masks_list = []
        actual_max_q_length = 0
        self.actual_max_tokens_in_word = 0
        for idx in tqdm(range(len(self.ordered_key_list)), desc="Converting"):
            # Get the data group associated with the given index.
            grouped_data_key = self.ordered_key_list[idx]
            trial = self.grouped_ia_data.get_group(grouped_data_key)
            # take trial info from first row
            trial_info = trial.iloc[0]
            key_ = trial_info[text_data.text_key_fields].astype(str).str.cat(sep="_")
            text_index = text_data.key_to_index[key_]
            (
                (
                    p_input_ids,
                    p_input_masks,
                    input_ids,
                    input_mask,
                    unused_correct_answer,
                    passage_length,
                    questions_order,
                ),
                inversions_list,
            ) = text_data[text_index]

            input_ids_list.append(input_ids)

            # add dimension if only one question
            input_ids_unsqueeze = input_ids
            input_mask_unsqueeze = input_mask
            if len(input_ids.shape) == 1:
                input_ids_unsqueeze = input_ids_unsqueeze.unsqueeze(dim=0)
                input_mask_unsqueeze = input_mask_unsqueeze.unsqueeze(dim=0)

            additional_tokens = 5 if self.prepend_eye_data else 3

            question_mask = input_mask_unsqueeze[
                :, passage_length + additional_tokens :
            ]
            question_ids = input_ids_unsqueeze[:, passage_length + additional_tokens :]

            # Assuming question_ids and question_mask are 2D tensors with shape (n_questions, seq_len)
            question_ids_padded = []
            question_masks_padded = []
            for i in range(self.n_duplicates):  # Process each question separately
                question_id = question_ids[i]
                question_m = question_mask[i]

                question_id = question_id[question_m != 0]
                question_m = question_m[question_m != 0]

                pad_length = self.max_q_len - len(question_id)
                if actual_max_q_length < len(question_id):
                    actual_max_q_length = len(question_id)

                question_id = torch.cat(
                    (
                        input_ids_unsqueeze[i, 0].unsqueeze(dim=0),
                        question_id,
                        torch.ones(pad_length, dtype=torch.long),
                    )
                )  # add [CLS] token at the beginning

                question_m = torch.cat(
                    (
                        input_mask_unsqueeze[i, 0].unsqueeze(dim=0),
                        question_m,
                        torch.zeros(pad_length, dtype=torch.long),
                    )
                )  # mask of [CLS] at the beginning

                # Replace the original question_ids and question_mask with the processed ones
                question_ids_padded.append(question_id)
                question_masks_padded.append(question_m)

            question_ids_list.append(question_ids_padded)
            question_masks_list.append(question_masks_padded)

            inversion_list_pads = self.max_seq_len - len(inversions_list)
            padded_inversions_list = inversions_list + [0] * inversion_list_pads
            inversions_lists.append(padded_inversions_list)
            inversions_lists_pads.append(inversion_list_pads)
            p_input_ids_list.append(p_input_ids)
            p_input_masks_list.append(p_input_masks)

            eyes = trial[self.ia_features].drop(
                columns=self.ia_categorical_features, errors="ignore"
            )

            if self.normalize:
                eyes = self.normalize_features(
                    eyes, normalize=self.normalize, mode="ia"
                )
            else:
                eyes = eyes.to_numpy()
            assert eyes is not None

            if self.prepend_eye_data:
                num_pre_eye_tokens = 0
            else:
                aligned_eyes = [eyes[inv_idx, :] for inv_idx in inversions_list]
                assert passage_length == len(aligned_eyes)
                eyes = np.stack(aligned_eyes)

                #  TODO left pad can be removed after we verify that it doesn't break anything.
                num_pre_eye_tokens = 1

            # Pad zero vectors for eyes vectors to account for [CLS] / [SEP] tokens TODO doc
            eye_seq_len, eyes_dim = eyes.shape
            eyes_pad_left = np.zeros((num_pre_eye_tokens, eyes_dim))

            # pad_length = max_seq_length - passage_length - 1  # -1 for [CLS] token TODO make use
            pad_length = self.max_eye_len - eye_seq_len - num_pre_eye_tokens
            eyes_pad_right = np.zeros((pad_length, eyes_dim))
            eyes = np.concatenate((eyes_pad_left, eyes, eyes_pad_right))

            inv_list_to_token_word_attn_mask = (
                self.model_name == ModelNames.POSTFUSION_MODEL
            )

            group_inversions = self.group_to_length(
                lst=inversions_list,
                col_pad_to_len=self.max_tokens_in_word,
                row_pad_to_len=self.max_eye_len,
                inv_list_to_token_word_attn_mask=inv_list_to_token_word_attn_mask,
            )
            if self.grouped_fixation_data is not None:
                scanpath = (
                    scanpath_tensor[idx, 0, :]
                    if self.n_duplicates > 1
                    else scanpath_tensor[idx, :]
                )
                group_inversions = group_inversions[scanpath]
            if self.n_duplicates > 1:
                eyes = np.repeat(eyes[np.newaxis, :], self.n_duplicates, axis=0)
                group_inversions = np.repeat(
                    group_inversions[np.newaxis, :], self.n_duplicates, axis=0
                )
            eyes_list.append(eyes)

            if self.prepend_eye_data:
                if self.grouped_fixation_data is not None:
                    pad_len = fixation_pads_tensor[idx]
                    seq_len = self.max_scanpath_len - pad_len

                else:
                    seq_len = eye_seq_len
                    pad_len = pad_length

                ones = np.ones((seq_len))
                zeroes = np.zeros((pad_len))
                eye_mask = np.concatenate((ones, zeroes), axis=0)
                if self.n_duplicates > 1:
                    eye_mask = np.repeat(
                        eye_mask[np.newaxis, :], self.n_duplicates, axis=0
                    )
                    axis = 1
                else:
                    axis = 0
                # Prepend the eye_mask to input_mask as it is part of the input
                input_mask = torch.from_numpy(
                    np.concatenate((eye_mask, input_mask), axis=axis)
                )

            input_masks_list.append(input_mask)

            y = trial_info[self.target_column]
            if self.prediction_mode == PredMode.SAME_CS_QUESTION:
                y = y - 1  # convert 1-indexed to 0-indexed
            labels_list.append(y)

            answer_map = self.determine_answer_map(
                trial_info=trial_info, questions_order=questions_order
            )
            answer_mappings.append(answer_map)

            grouped_inversions.append(group_inversions)

        input_ids_tensor = torch.stack(input_ids_list)
        input_masks_tensor = torch.stack(input_masks_list)
        labels_tensor = torch.tensor(labels_list, dtype=torch.long)
        eyes_tensor = torch.tensor(np.array(eyes_list), dtype=torch.float32)
        answer_mappings_tensor = torch.tensor(answer_mappings, dtype=torch.long)
        grouped_inversions_tensor = torch.stack(grouped_inversions)
        question_ids_tensor = torch.tensor(
            np.array(question_ids_list), dtype=torch.long
        )
        question_masks_tensor = torch.tensor(
            np.array(question_masks_list), dtype=torch.long
        )

        print(f"{self.actual_max_tokens_in_word=} but using {self.max_tokens_in_word=}")
        print(f"{actual_max_q_length=}; {self.max_q_len=}")

        # TODO consider replacing with BatchData from base_data directly to avoid this
        # TODO also consider computing these anyways all the time and just not use. (as is done now practically)
        if use_eyes_only:
            return (
                (
                    TorchTensorDataset(
                        eyes_tensor,
                        fixation_tensor,
                        fixation_pads_tensor,
                        scanpath_tensor,
                        scanpath_pads_tensor,
                        trial_level_features_tensor,
                    ),
                    labels_tensor,
                )
                if self.grouped_fixation_data is not None
                else (
                    TorchTensorDataset(eyes_tensor, trial_level_features_tensor),
                    labels_tensor,
                ),
            )
        elif self.grouped_fixation_data is not None:
            return (
                TorchTensorDataset(
                    torch.stack(p_input_ids_list),  # not in use by several models
                    torch.stack(p_input_masks_list),  # not in use by several models
                    input_ids_tensor,
                    input_masks_tensor,
                    eyes_tensor,
                    answer_mappings_tensor,
                    fixation_tensor,
                    fixation_pads_tensor,  # not in use by several models
                    scanpath_tensor,  # not in use by several models
                    scanpath_pads_tensor,
                    torch.tensor(
                        inversions_lists, dtype=torch.long
                    ),  # not in use by several models
                    torch.tensor(
                        inversions_lists_pads, dtype=torch.long
                    ),  # not in use by several models
                    grouped_inversions_tensor,
                    trial_level_features_tensor,  # not in use by several models
                    question_ids_tensor,
                    question_masks_tensor,
                ),
                labels_tensor,
            )

        else:
            return (
                TorchTensorDataset(
                    input_ids_tensor,
                    input_masks_tensor,
                    eyes_tensor,
                    answer_mappings_tensor,
                    grouped_inversions_tensor,
                    question_ids_tensor,
                    question_masks_tensor,
                    torch.stack(p_input_ids_list),  # not in use by several models
                    torch.stack(p_input_masks_list),  # not in use by several models
                    trial_level_features_tensor,
                ),
                labels_tensor,
            )

    def normalize_features(
        self,
        x: pd.DataFrame | pd.Series,
        normalize: NormalizationModes,
        mode: Literal["ia", "fixation", "trial_level"],
    ) -> np.ndarray:
        """
        Normalize features based on the specified mode.

        Args:
            x (pd.DataFrame | pd.Series): The features to normalize.
            normalize (NormalizationModes): The normalization mode.
            mode (Literal["ia", "fixation", "trial_level"]): The mode of normalization.

        Returns:
            np.ndarray: The normalized features.
        """
        x = x.drop(columns=self.ia_categorical_features, errors="ignore")
        if mode == "ia":
            scaler = self.ia_scaler
        elif mode == "fixation":
            scaler = self.fixation_scaler
        elif mode == "trial_level":
            scaler = self.trial_level_scaler
        else:
            raise ValueError(f"Invalid mode: {mode}")

        if normalize == NormalizationModes.NONE:
            return x.to_numpy()
        x_input = pd.DataFrame(x).T if isinstance(x, pd.Series) else x
        if normalize in [NormalizationModes.ALL, "ALL"]:
            normalized_x = scaler.transform(x_input)
        elif normalize == NormalizationModes.TRIAL:
            normalized_x = scaler.fit_transform(x_input)
        else:
            raise ValueError(
                f"Invalid value for normalize: {normalize}, type: {type(normalize)}"
            )
        return normalized_x  # type: ignore

    @staticmethod
    def add_missing_categories_and_flatten(
        grouped_gsf_features: pd.DataFrame,
        groupby_fields: list,
        groupby_type_: str,
    ) -> dict[str, int | float | np.float64]:
        """
        Add missing categories and flatten the grouped GSF features.

        Args:
            grouped_gsf_features (pd.DataFrame): The grouped GSF features.
            groupby_fields (list): The fields to group by.
            groupby_type_ (str): The type of grouping.

        Returns:
            dict[str, int | float | np.float64]: The flattened GSF features.
        """
        new_index = grouped_gsf_features.index.union(
            pd.Index(groupby_fields)
        ).drop_duplicates()
        if len(groupby_fields) < len(new_index):
            print(
                f"Missing categories: {new_index.difference(groupby_fields)} in {groupby_type_}!"
            )
        grouped_gsf_features = grouped_gsf_features.reindex(new_index, fill_value=0)
        grouped_df_reset = grouped_gsf_features.reset_index()

        melted_ = grouped_df_reset.melt(
            id_vars=grouped_df_reset.columns[0],  # Use the first column as the id_vars
            var_name="variable",  # Name of the new variable column
            value_name="value",  # Name of the new value column
        )
        # If you want to add the groupby_type_ to the feature name so have feature names
        melted_["feature_name"] = (
            groupby_type_
            + "_"
            + melted_["index"].astype(str)
            + "_"
            + melted_["variable"]
        )
        res_df = (
            melted_[["feature_name", "value"]].set_index("feature_name").sort_index()
        )
        # create a dict {feature_name: value}
        res_dict = res_df.to_dict()["value"]
        return res_dict
        # return melted_.sort_values(by="variable").value

    @staticmethod
    def get_gaze_entropy_features(
        x_means,
        y_means,
        x_dim=2560,
        y_dim=1440,
        patch_size=138,  # ±193 patches
    ) -> dict[str, int | float | np.float64]:
        """
        Compute gaze entropy features.

        Args:
            x_means (np.ndarray): The x-coordinates of fixations.
            y_means (np.ndarray): The y-coordinates of fixations.
            x_dim (int, optional): The screen horizontal pixels. Defaults to 2560.
            y_dim (int, optional): The screen vertical pixels. Defaults to 1440.
            patch_size (int, optional): The size of patches to use. Defaults to 138.

        Returns:
            dict[str, int | float | np.float64]: The gaze entropy features.
        """

        # Gaze entropy measures detect alcohol-induced driver impairment - ScienceDirect
        # https://www.sciencedirect.com/science/article/abs/pii/S0376871619302789
        # computes the gaze entropy features
        # params:
        #    x_means: x-coordinates of fixations
        #    y_means: y coordinates of fixations
        #    x_dim: screen horizontal pixels
        #    y_dim: screen vertical pixels
        #    patch_size: size of patches to use
        # Based on https://github.com/aeye-lab/etra-reading-comprehension
        def calc_patch(patch_size, mean):
            return int(np.floor(mean / patch_size))

        def entropy(value):
            return value * (np.log(value) / np.log(2))

        # dictionary of visited patches
        patch_dict = {}
        # dictionary for patch transitions
        trans_dict = {}
        pre = None
        for i in range(len(x_means)):
            x_mean = x_means[i]
            y_mean = y_means[i]
            patch_x = calc_patch(patch_size, x_mean)
            patch_y = calc_patch(patch_size, y_mean)
            cur_point = f"{str(patch_x)}_{str(patch_y)}"
            if cur_point not in patch_dict:
                patch_dict[cur_point] = 0
            patch_dict[cur_point] += 1
            if pre is not None:
                if pre not in trans_dict:
                    trans_dict[pre] = []
                trans_dict[pre].append(cur_point)
            pre = cur_point

        # stationary gaze entropy
        # SGE
        sge = 0
        x_max = int(x_dim / patch_size)
        y_max = int(y_dim / patch_size)
        fix_number = len(x_means)
        for i in range(x_max):
            for j in range(y_max):
                cur_point = f"{str(i)}_{str(j)}"
                if cur_point in patch_dict:
                    cur_prop = patch_dict[cur_point] / fix_number
                    sge += entropy(cur_prop)
        sge = sge * -1

        # gaze transition entropy
        # GTE
        gte = 0
        for patch in trans_dict:
            cur_patch_prop = patch_dict[patch] / fix_number
            cur_destination_list = trans_dict[patch]
            (values, counts) = np.unique(cur_destination_list, return_counts=True)
            inner_sum = 0
            for i in range(len(values)):
                cur_count = counts[i]
                cur_prob = cur_count / np.sum(counts)
                cur_entropy = entropy(cur_prob)
                inner_sum += cur_entropy
            gte += cur_patch_prop * inner_sum
        gte = gte * -1
        return {"fixation_feature_SGE": sge, "fixation_feature_GTE": gte}

    @staticmethod
    def compute_fixation_trial_level_features(
        trial: pd.DataFrame,
        modes: list[ItemLevelFeaturesModes] = [ItemLevelFeaturesModes.DAVID],
        return_feature_names: bool = False,
    ) -> Union[pd.Series, Tuple[pd.Series, list[str]]]:
        """
        Compute fixation trial-level features.

        Args:
            trial (pd.DataFrame): The trial data.
            modes (list[ItemLevelFeaturesModes], optional): The modes for computing features. Defaults to [ItemLevelFeaturesModes.DAVID].
            return_feature_names (bool, optional): Whether to return feature names. Defaults to False.

        Returns:
            Union[pd.Series, Tuple[pd.Series, list[str]]]: The computed features and optionally their names.
        """
        trial_level_features = {}
        if (
            ItemLevelFeaturesModes.DAVID in modes
            or ItemLevelFeaturesModes.DAVID_EYES_ONLY in modes
        ):
            gaze_features = ETDataset.get_gaze_entropy_features(
                x_means=trial["CURRENT_FIX_X"].values,
                y_means=trial["CURRENT_FIX_Y"].values,
            )
            trial_level_features.update(gaze_features)

            total_num_fixations = len(trial)
            trial_level_features["total_num_fixations"] = total_num_fixations

            total_num_words = trial["TRIAL_IA_COUNT"].drop_duplicates().values[0]
            trial_level_features["total_num_words"] = total_num_words

            if ItemLevelFeaturesModes.DAVID in modes:
                for cluster_by in ["LengthCategory", "POS"]:
                    grouped_means = trial.groupby(cluster_by)[
                        ["IA_DWELL_TIME", "IA_FIRST_FIXATION_DURATION"]
                    ].transform("mean")
                    for et_measure in ["IA_DWELL_TIME", "IA_FIRST_FIXATION_DURATION"]:
                        trial[f"{cluster_by}_normalized_{et_measure}"] = (
                            trial[et_measure] / grouped_means[et_measure]
                        )

                """
                No. values in each groupby type:
                is_content_word 2 (in beyelstm originally 3)
                ptb_pos 5 (in beyelstm originally 5)
                Entity 20 (in beyelstm originally 11)
                POS 17 (in beyelstm originally 16)
                """
                for groupby_type_, groupby_fields in groupby_mappings:
                    grouped_gsf_features = trial.groupby(groupby_type_)[
                        gsf_features
                    ].mean()
                    melted_gsf_features = ETDataset.add_missing_categories_and_flatten(
                        grouped_gsf_features=grouped_gsf_features,
                        groupby_fields=groupby_fields,
                        groupby_type_=groupby_type_,
                    )
                    for feature_name, feature_value in melted_gsf_features.items():
                        trial_level_features[feature_name] = feature_value

                    # assert no nans
                    nan_columns = grouped_gsf_features.columns[
                        grouped_gsf_features.isnull().any()
                    ]
                    if not nan_columns.empty:
                        grouped_gsf_features_with_nans = grouped_gsf_features[
                            nan_columns
                        ]
                        warnings.warn(
                            f"NaNs in {groupby_type_} features: {grouped_gsf_features_with_nans}"
                        )
        if ItemLevelFeaturesModes.LENNA in modes:
            # mean saccade duration -> mean "NEXT_SAC_DURATION"
            to_compute_features = [
                "NEXT_SAC_DURATION",
                "NEXT_SAC_AVG_VELOCITY",
                "NEXT_SAC_AMPLITUDE",
            ]
            for feature_to_compute in to_compute_features:
                trial_level_features[feature_to_compute + "_mean"] = trial[
                    feature_to_compute
                ].mean()
                trial_level_features[feature_to_compute + "_max"] = trial[
                    feature_to_compute
                ].max()
        if ItemLevelFeaturesModes.DIANE in modes:
            # mean fixation duration -> mean "CURRENT_FIX_DURATION"
            trial_level_features["CURRENT_FIX_DURATION_mean"] = trial[
                "CURRENT_FIX_DURATION"
            ].mean()

            # mean forward saccade length:
            # * "normalized_ID+1" = "normalized_ID" of the next fixation (row)
            trial["normalized_ID+1"] = trial["normalized_ID"].shift(-1)
            # * mean "NEXT_SAC_AMPLITUDE" where "normalized_ID+1" > "normalized_ID"
            forward_saccade_length = trial[
                trial["normalized_ID+1"] > trial["normalized_ID"]
            ]["NEXT_SAC_AMPLITUDE"].mean()
            trial_level_features["forward_saccade_length_mean"] = forward_saccade_length

            # regression rate - backward saccade rate
            # * using "normalized_ID+1" = "normalized_ID" of the next fixation (row)
            # * regressopn rate - % of rows where "normalized_ID+1" < "normalized_ID"
            regression_rate = (
                trial["normalized_ID+1"] < trial["normalized_ID"]
            ).sum() / len(trial)
            trial_level_features["regression_rate"] = regression_rate

        if ItemLevelFeaturesModes.FIX_SEQ_DISTANCSE_SKEW in modes:
            xy_arr = list(
                trial.sort_values(by="CURRENT_FIX_INTEREST_AREA_INDEX")[
                    ["CURRENT_FIX_X", "CURRENT_FIX_Y"]
                ].values
            )
            # compute L2 distance between consecutive fixations
            fix_diffs = [
                np.linalg.norm(xy_arr[i] - xy_arr[i - 1])
                for i in range(1, len(xy_arr))
                # if xy_arr[i][0] > xy_arr[i - 1][0]
            ]
            # remove extreme outliers 0.99 quantile
            fix_diffs = [
                fix_diff
                for fix_diff in fix_diffs
                if fix_diff < np.quantile(fix_diffs, 0.99)
            ]
            trial_level_features["xy_transitions_skewness"] = np.abs(
                skew(fix_diffs, axis=0, bias=True)
            )

            trial_level_features["xy_transitions_grad_skewness"] = np.abs(
                skew(np.gradient(fix_diffs), axis=0, bias=True)
            )

            # fix_dist_second_gradients = np.gradient(fix_diffs, 2)
            # trial_level_features["xy_transitions_2nd_grad_var"] = np.var(
            #     fix_dist_second_gradients
            # )

        if ItemLevelFeaturesModes.SACCADE_NETWORK in modes:
            # create a networkx graph from the scanpath (edges are the records of trial[['CURRENT_FIX_INTEREST_AREA_INDEX', 'NEXT_FIX_INTEREST_AREA_INDEX']])
            # compute the triad census of the graph
            import networkx as nx

            # create a networkx graph from the scanpath (Digraph)
            G = nx.DiGraph()
            # each word in the trial is a node
            G.add_nodes_from(
                range(
                    0,
                    trial["num_of_words_in_trial"].values[0],
                )
            )

            G.add_edges_from(
                trial[
                    ["CURRENT_FIX_INTEREST_AREA_INDEX", "NEXT_FIX_INTEREST_AREA_INDEX"]
                ].values
            )
            # metrics["Num_Nodes"] = G.number_of_nodes()

            # trial_level_features["Num_Edges"] = G.number_of_edges()

            trial_level_features["Avg_Degree"] = (
                sum(dict(G.degree()).values()) / G.number_of_nodes()
            )

            # Density
            trial_level_features["Density"] = nx.density(G)

            # Average Clustering
            trial_level_features["Avg_CC"] = nx.average_clustering(G)

            # Average Betweenness and Closeness Centrality
            trial_level_features["Avg_Betweenness"] = (
                sum(nx.betweenness_centrality(G).values()) / G.number_of_nodes()
            )
            trial_level_features["Avg_Closeness"] = (
                sum(nx.closeness_centrality(G).values()) / G.number_of_nodes()
            )

            # More Metrics
            trial_level_features["Transitivity"] = nx.transitivity(
                G
            )  # Global clustering coefficient

            # triadic_census = nx.triadic_census(G)
            # num_nodes = G.number_of_nodes()
            # for triad_type, count in triadic_census.items():
            #     trial_level_features[f"Triad_{triad_type}"] = count / comb(num_nodes, 3)

            undirected_G = G.to_undirected(as_view=True)
            trial_level_features["num_bridges"] = len(list(nx.bridges(undirected_G)))

        if ItemLevelFeaturesModes.TOTAL_READING_TIME in modes:
            pass
        if ItemLevelFeaturesModes.AVERAGE_DWELL_TIME in modes:
            pass
        if ItemLevelFeaturesModes.READING_SPEED in modes:
            pass

        if return_feature_names:
            return pd.Series(trial_level_features), list(trial_level_features.keys())
        else:
            return pd.Series(trial_level_features)

    @staticmethod
    def compute_ia_trial_level_features(
        trial: pd.DataFrame,
        modes: list[ItemLevelFeaturesModes] = [ItemLevelFeaturesModes.DAVID],
    ) -> Union[pd.Series, Tuple[pd.Series, list[str]]]:
        """
        Compute IA trial-level features.

        Args:
            trial (pd.DataFrame): The trial data.
            modes (list[ItemLevelFeaturesModes], optional): The modes for computing features. Defaults to [ItemLevelFeaturesModes.DAVID].

        Returns:
            Union[pd.Series, Tuple[pd.Series, list[str]]]: The computed features and optionally their names.
        """
        # def calc_fixation_counts_probs_or_realizations(trial: pd.DataFrame):
        #     """
        #     Probability in case probability columns exist, otherwise the realization.
        #     The probability columns are output of EZ-Reader and not onestop
        #     """
        #     prob_or_real_once = 0
        #     prob_or_real_twice_or_more = 0
        #     if "probability_of_fixating_once" in trial.columns:
        #         prob_or_real_once = trial["probability_of_fixating_once"].mean()
        #     else:
        #         prob_or_real_twice_or_more = (trial["IA_FIXATION_COUNT"] > 0).mean()

        #     if "probability_of_fixating_two_or_more_times" in trial.columns:
        #         prob_or_real_twice_or_more = trial[
        #             "probability_of_fixating_two_or_more_times"
        #         ].mean()
        #     else:
        #         prob_or_real_twice_or_more = (trial["IA_FIXATION_COUNT"] > 1).mean()

        #     return prob_or_real_once, prob_or_real_twice_or_more

        def calc_reading_speed(trial: pd.DataFrame) -> float:
            num_of_words = len(trial)
            return num_of_words / (trial["PARAGRAPH_RT"].values[0])

        def calc_inverse_mean_TFD(trial: pd.DataFrame) -> float:
            return 1 / trial["IA_DWELL_TIME"].mean()

        def calc_global_skip_rate(trial: pd.DataFrame) -> float:
            return trial["total_skip"].mean()

        trial_level_features = {}
        if ItemLevelFeaturesModes.DAVID in modes:
            pass
        if ItemLevelFeaturesModes.DAVID_EYES_ONLY in modes:
            pass
        if ItemLevelFeaturesModes.LENNA in modes:
            # skip rate -> mean "IA_DWELL_TIME" == 0
            if ItemLevelFeaturesModes.SKIP_RATE not in modes:  # avoid duplicate feature
                trial_level_features["skip_rate"] = calc_global_skip_rate(trial)

            # number of fixations -> sum "IA_FIXATION_COUNT"
            trial_level_features["num_of_fixations"] = trial["IA_FIXATION_COUNT"].sum()

            # reading speed = mean dwell time
            trial_level_features["mean_TFD"] = trial["IA_DWELL_TIME"].mean()

        if ItemLevelFeaturesModes.DIANE in modes:
            # reading time = words per minute -> num_of_words / "PARAGRAPH_RT"
            # num_of_words is the number of rows in the trial
            # TODO Duplicated feature
            trial_level_features["reading_speed"] = calc_reading_speed(trial)

            # first pass skip rate -> mean "IA_SKIP"
            trial_level_features["first_pass_skip_rate"] = trial["IA_SKIP"].mean()

            # mean first fixation duration -> mean "IA_FIRST_FIXATION_DURATION"
            trial_level_features["mean_FFD"] = trial[
                "IA_FIRST_FIXATION_DURATION"
            ].mean()

            # mean gaze duration -> mean "IA_FIRST_RUN_DWELL_TIME"
            trial_level_features["mean_GD"] = trial["IA_FIRST_RUN_DWELL_TIME"].mean()

            # mean word reading time -> mean "IA_DWELL_TIME"
            # TODO Duplicated feature
            trial_level_features["mean_TFD"] = trial["IA_DWELL_TIME"].mean()

            # https://tmalsburg.github.io/MeziereEtAl2021MS.pdf
            # go-past time (i.e., the sum of fixations on a word up to when it
            # is exited to its right, including all regressions to the left of the word
            trial_level_features["mean_go_past_time"] = trial[
                "IA_SELECTIVE_REGRESSION_PATH_DURATION"
            ].mean()
        if ItemLevelFeaturesModes.TOTAL_READING_TIME in modes:
            # total reading time -> sum "IA_DWELL_TIME"
            trial_level_features["total_reading_time"] = trial["IA_DWELL_TIME"].sum()
        if ItemLevelFeaturesModes.AVERAGE_DWELL_TIME in modes:
            # average dwell time -> mean "IA_DWELL_TIME"
            trial_level_features["mean_TFD"] = trial["IA_DWELL_TIME"].mean()
        if ItemLevelFeaturesModes.READING_SPEED in modes:
            trial_level_features["reading_speed"] = calc_reading_speed(trial)
        if ItemLevelFeaturesModes.RESPONSE_TO_LING in modes:
            # filtered_trial = trial[
            #     # (trial["IA_FIRST_FIX_PROGRESSIVE"] == 1)
            #     (trial["start_of_line"] == 0) & (trial["end_of_line"] == 0)
            #     # & (trial["IA_SKIP"] == 0)
            #     # TODO Filter out numerical?
            # ]
            for outcome_var in [
                "IA_DWELL_TIME",
                "IA_FIRST_FIXATION_DURATION",
                "IA_FIRST_RUN_DWELL_TIME",
                "total_skip",
            ]:
                # normalize the outcome
                filtered_trial = trial.copy()
                if outcome_var != "total_skip":
                    filtered_trial = filtered_trial[filtered_trial[outcome_var] > 0]

                filtered_trial[f"{outcome_var}_normalized"] = (
                    filtered_trial[outcome_var] - filtered_trial[outcome_var].mean()
                ) / filtered_trial[outcome_var].std()

                # we don't use logistic regression for total_skip because in EZ Reader it outputs probabilities
                model = ols(
                    f"{outcome_var}_normalized ~ 1 + word_length + wordfreq_frequency + gpt2_surprisal + word_length:wordfreq_frequency + normalized_ID",
                    data=filtered_trial,
                ).fit()
                coefficients = model.params[1:]  # skip the intercept

                for feature, coefficient in zip(
                    [
                        f"resp_to_Length_{outcome_var}",
                        f"resp_to_wordfreq_frequency_{outcome_var}",
                        f"resp_to_gpt2_surprisal_{outcome_var}",
                        f"resp_to_Length_wordfreq_frequency_{outcome_var}",
                        f"resp_to_normalized_ID_{outcome_var}",
                    ],
                    coefficients,
                ):
                    trial_level_features[feature] = coefficient

        # if ItemLevelFeaturesModes.FIX_SEQ_DISTANCSE_SKEW in modes:
        #     # trial_level_features["normalized_incoming_regression_count_mean"] = trial[
        #     #     "normalized_incoming_regression_count"
        #     # ].mean()
        #     POS_with_rr_diff = ["ADJ", "PROPN", "NUM", "VERB", "NOUN", "ADV"]
        #     # calculate mean IA_DWELL_TIME for each POS
        #     for pos in POS_with_rr_diff:
        #         pos_mean = trial[trial["POS"] == pos]["IA_DWELL_TIME"].mean()
        #         if np.isnan(pos_mean):
        #             pos_mean = 0
        #         trial_level_features[f"POS_{pos}_normalized_IA_DWELL_TIME"] = pos_mean
        #     # skip rate for LengthCategory==0
        #     for measure, len_cat in zip(
        #         ["IA_SKIP", "IA_DWELL_TIME", "IA_DWELL_TIME"], [0, 2, 3]
        #     ):
        #         len_can_mean = trial[trial["LengthCategory"] == len_cat][measure].mean()
        #         if np.isnan(len_can_mean):
        #             len_can_mean = 0
        #         trial_level_features[f"LengthCategory_{len_cat}_mean_{measure}"] = (
        #             len_can_mean
        #         )

        # max_seqLen_noFixation

        if ItemLevelFeaturesModes.SKIP_RATE in modes:
            trial_level_features["skip_rate"] = calc_global_skip_rate(trial)

        if ItemLevelFeaturesModes.INVERSE_MEAN_TFD in modes:
            trial_level_features["inverse_mean_TFD"] = calc_inverse_mean_TFD(trial)

        if ItemLevelFeaturesModes.EZREADER_SUPPORTED_BASIC_MEASURES in modes:
            trial_level_features["skip_rate"] = calc_global_skip_rate(trial)
            trial_level_features["reading_speed"] = calc_reading_speed(trial)

            fixated_only_trial = trial[trial["IA_DWELL_TIME"] > 0]

            trial_level_features["mean_FFD"] = fixated_only_trial[
                "IA_FIRST_FIXATION_DURATION"
            ].mean()

            trial_level_features["num_of_fixations"] = fixated_only_trial[
                "IA_FIXATION_COUNT"
            ].sum()

            # mean gaze duration -> mean "IA_FIRST_RUN_DWELL_TIME"
            trial_level_features["mean_GD"] = fixated_only_trial[
                "IA_FIRST_RUN_DWELL_TIME"
            ].mean()

            trial_level_features["mean_reg_per_word"] = fixated_only_trial[
                "IA_REGRESSION_IN_COUNT"
            ].mean()

            # mean word reading time -> mean "IA_DWELL_TIME"
            trial_level_features["mean_TFD"] = fixated_only_trial[
                "IA_DWELL_TIME"
            ].mean()

            # count the number of rows with TFD - GD > 0
            trial_level_features["num_of_words_with_TFD_GD_diff"] = (
                (
                    fixated_only_trial["IA_DWELL_TIME"]
                    - fixated_only_trial["IA_FIRST_RUN_DWELL_TIME"]
                )
                .gt(0)
                .sum()
            ) / len(fixated_only_trial)

            # mean more than first run dwell time (take TFD - GD, devide by fixation count - 1 (unless 0))
            fixated_more_than_once_trial = fixated_only_trial[
                fixated_only_trial["IA_FIXATION_COUNT"] > 1
            ]
            if len(fixated_more_than_once_trial) > 0:
                trial_level_features["mean_without_first_run_dwell_time"] = (
                    (
                        fixated_more_than_once_trial["IA_DWELL_TIME"]
                        - fixated_more_than_once_trial["IA_FIRST_RUN_DWELL_TIME"]
                    )
                    .div(fixated_only_trial["IA_FIXATION_COUNT"] - 1)
                    .mean()
                )
                # if it's nan, set to 0
                if np.isnan(trial_level_features["mean_without_first_run_dwell_time"]):
                    trial_level_features["mean_without_first_run_dwell_time"] = 0
            else:
                trial_level_features["mean_without_first_run_dwell_time"] = 0

        series_features = pd.Series(trial_level_features)

        # assert that there are no nans' and if so, print the series
        assert not series_features.isnull().any(), print(series_features)
        # if the series contains nans print it
        if series_features.isnull().any():
            warnings.warn(f"NaNs in trial level features: {series_features}")

        return series_features

    def compute_trial_level_features_parallel(
        self,
        raw_fixation_data: pd.DataFrame | None,
        raw_ia_data: pd.DataFrame,
        trial_groupby_columns: list[str],
    ) -> pd.DataFrame:
        """
        Compute trial-level features in parallel.

        Args:
            raw_fixation_data (pd.DataFrame | None): The raw fixation data.
            raw_ia_data (pd.DataFrame): The raw IA data.
            trial_groupby_columns (list[str]): The columns to group by for trials.

        Returns:
            pd.DataFrame: The computed trial-level features.
        """
        if raw_fixation_data is not None:
            num_of_words_in_trials_series = raw_ia_data.groupby(
                trial_groupby_columns
            ).apply(len)
            num_of_words_in_trials_series.name = "num_of_words_in_trial"
            raw_fixation_data = raw_fixation_data.merge(
                num_of_words_in_trials_series, on=trial_groupby_columns, how="left"
            )

            compute_fixation_trial_level_features_func = partial(
                self.compute_fixation_trial_level_features,
                modes=self.item_level_features_modes,
            )

        # pass the function with the mode as a partial function
        compute_ia_trial_level_features_func = partial(
            self.compute_ia_trial_level_features, modes=self.item_level_features_modes
        )

        try:  # 22 vs 137 seconds
            print("Using swifter for parallel processing of trial level features.")
            if raw_fixation_data is not None:
                fixation_data_trial_level_features = raw_fixation_data.swifter.groupby(
                    trial_groupby_columns
                ).apply(compute_fixation_trial_level_features_func)
            ia_data_trial_level_features = raw_ia_data.swifter.groupby(
                trial_groupby_columns
            ).apply(compute_ia_trial_level_features_func)

        except Exception as e:
            print(  # TODO not supported anymore, use another library
                "Swift not found. Install `mamba install -c conda-forge swifter` and `pip install ray` to use it."
            )
            print(e)
            if raw_fixation_data is not None:
                fixation_data_trial_level_features = raw_fixation_data.groupby(
                    trial_groupby_columns
                ).apply(compute_fixation_trial_level_features_func)
            ia_data_trial_level_features = raw_ia_data.groupby(
                trial_groupby_columns
            ).apply(compute_ia_trial_level_features_func)

        if raw_fixation_data is not None:
            # merge the two trial level features
            trial_level_features = pd.concat(
                [fixation_data_trial_level_features, ia_data_trial_level_features],
                axis=1,
            )
        else:
            trial_level_features = ia_data_trial_level_features

        return trial_level_features  # type: ignore

    def create_trial_level_features_identifier(self, use_fix_rep: bool) -> str:
        """
        Create an identifier for trial-level features.

        Args:
            use_fix_rep (bool): Whether to use fixation report.

        Returns:
            str: The trial-level features identifier.
        """
        return (
            (
                f"{self.data_name}_{self.prediction_mode}__use_fix_rep_{use_fix_rep}_"  # the prediction mode is added because the dataframe of the trial level features index is affected by the target column
                + f"_ilfm={{{'_'.join([x if not isinstance(x, ItemLevelFeaturesModes) else x.value for x in self.item_level_features_modes])}}}"
            )
            if self.compute_trial_level_features
            else ""
        )

    def create_features_identifier(
        self,
        model_cfg: Union[DLModelArgs, MLModelArgs],
        trial_level_features_identifier: str,
    ) -> str:
        """
        Create an identifier for features.

        Args:
            model_cfg (Union[BaseModelArgs, MLModelArgs]): The model configuration.
            trial_level_features_identifier (str): The trial-level features identifier.

        Returns:
            str: The features identifier.
        """
        Base_feature_name_path = (
            f"{self.data_name}_"
            f"eyes-only={model_cfg.prediction_config.use_eyes_only}_"
            f"prepend-eyes={self.prepend_eye_data}_"
            f"norm={self.normalize}_"
            f"max-text={self.max_seq_len}_"
            f"max-eye={self.max_eye_len}_"
            f"{self.model_name}_"
            f"answers={model_cfg.prediction_config.add_answers}_"
            f"fixation={model_cfg.use_fixation_report}_"
            f"pred-mode={self.prediction_mode}_"
            f"{self.concat_or_duplicate}_"
            f"preorder={model_cfg.preorder}_"
            f"trial-level={model_cfg.compute_trial_level_features}_"
            f"fix-pc-to-use={model_cfg.experiment_var_fixations_to_use_percentage}_"
            f"fixt-dim={model_cfg.fixation_dim}_"
            f"qaug={int(self.question_augmentations)}"
        )

        if model_cfg.compute_trial_level_features:
            return f"{Base_feature_name_path}/{trial_level_features_identifier}"

        return f"{Base_feature_name_path}"


@staticmethod
def add_missing_features(
    et_data: pd.DataFrame, trial_groupby_columns: list, mode: Literal["ia", "fixation"]
) -> pd.DataFrame:
    """
    Add and transform features in the given DataFrame.

    This function adds and transforms several features in the DataFrame. It also creates
    new features based on existing ones.

    Args:
        et_data (pd.DataFrame): The input DataFrame. It should have the following columns:
            - ptb_pos
            - is_content_word
            - NEXT_FIX_INTEREST_AREA_INDEX
            - CURRENT_FIX_INTEREST_AREA_INDEX
            - IA_REGRESSION_IN_COUNT
            - IA_REGRESSION_OUT_FULL_COUNT
            - IA_FIXATION_COUNT
        trial_groupby_columns (list): A list of column names to group by when calculating sums.

    Returns:
        pd.DataFrame: The DataFrame with added and transformed features. The function creates the following new features:
            - ptb_pos: Transformed from categorical to numerical using a mapping dictionary.
            - is_content_word: Converted to integer type.
            - is_reg: Indicates whether the next fixation interest area index is less than the current one.
            - is_progressive: Indicates whether the next fixation interest area index is greater than the current one.
            - is_reg_sum: The sum of is_reg for each group defined by trial_groupby_columns.
            - is_progressive_sum: The sum of is_progressive for each group defined by trial_groupby_columns.
            - IA_REGRESSION_IN_COUNT_sum: The sum of IA_REGRESSION_IN_COUNT for each group defined by trial_groupby_columns.
            - normalized_outgoing_regression_count: The ratio of IA_REGRESSION_OUT_FULL_COUNT to is_reg_sum.
            - normalized_outgoing_progressive_count: The ratio of the difference between IA_FIXATION_COUNT and IA_REGRESSION_OUT_FULL_COUNT to is_progressive_sum.
            - normalized_incoming_regression_count: The ratio of IA_REGRESSION_IN_COUNT to IA_REGRESSION_IN_COUNT_sum.
            # These are used for Syntactic Clusters with Universal Dependencies PoS and Information Clusters [Berzak et al. 2017]
            - LengthCategory: The length category of the word based on the word_length column.
            - LengthCategory_normalized_IA_DWELL_TIME: IA_DWELL_TIME normalized by the mean IA_DWELL_TIME of the LengthCategory group.
            - POS_normalized_IA_DWELL_TIME: IA_DWELL_TIME normalized by the mean IA_DWELL_TIME of the POS group.
            - LengthCategory_normalized_IA_FIRST_FIXATION_DURATION: IA_FIRST_FIXATION_DURATION normalized by the mean IA_FIRST_FIXATION_DURATION of the LengthCategory group.
            - POS_normalized_IA_FIRST_FIXATION_DURATION: IA_FIRST_FIXATION_DURATION normalized by the mean IA_FIRST_FIXATION_DURATION of the POS group.
    """
    # Map ptb_pos values to numbers
    value_to_number = {"FUNC": 0, "NOUN": 1, "VERB": 2, "ADJ": 3, "UNKNOWN": 4}
    et_data["ptb_pos"] = et_data["ptb_pos"].map(value_to_number)

    # Convert is_content_word to integer
    et_data["is_content_word"] = et_data["is_content_word"].astype(int)

    # Define the boundaries of the bins by word length
    bins = [0, 2, 5, 11, np.inf]  # 0-1, 2-4, 5-10, 11+
    # Define the labels for the bins
    labels = [0, 1, 2, 3]
    et_data["LengthCategory"] = pd.cut(
        et_data["word_length"], bins=bins, labels=labels, right=False
    )

    if mode == "fix":
        # Add is_reg and is_progressive features
        et_data["is_reg"] = (
            et_data["NEXT_FIX_INTEREST_AREA_INDEX"]
            < et_data["CURRENT_FIX_INTEREST_AREA_INDEX"]
        )
        et_data["is_progressive"] = (
            et_data["NEXT_FIX_INTEREST_AREA_INDEX"]
            > et_data["CURRENT_FIX_INTEREST_AREA_INDEX"]
        )

        # Calculate sums for is_reg, is_progressive, and IA_REGRESSION_IN_COUNT
        grouped_sums = et_data.groupby(trial_groupby_columns)[
            ["is_reg", "is_progressive", "IA_REGRESSION_IN_COUNT"]
        ].transform("sum")

        # Add sum features
        et_data["is_reg_sum"] = grouped_sums["is_reg"]
        et_data["is_progressive_sum"] = grouped_sums["is_progressive"]
        et_data["IA_REGRESSION_IN_COUNT_sum"] = grouped_sums["IA_REGRESSION_IN_COUNT"]

        # Add normalized count features
        et_data["normalized_outgoing_regression_count"] = (
            et_data["IA_REGRESSION_OUT_FULL_COUNT"] / et_data["is_reg_sum"]
        )
        et_data["normalized_outgoing_progressive_count"] = (
            et_data["IA_FIXATION_COUNT"] - et_data["IA_REGRESSION_OUT_FULL_COUNT"]
        ) / et_data["is_progressive_sum"]  # approximation
        et_data["normalized_incoming_regression_count"] = (
            et_data["IA_REGRESSION_IN_COUNT"] / et_data["IA_REGRESSION_IN_COUNT_sum"]
        )

        et_data.fillna(
            {
                "normalized_outgoing_regression_count": 0,
                "normalized_outgoing_progressive_count": 0,
                "normalized_incoming_regression_count": 0,
            },
            inplace=True,
        )

    # fillna with 0 for the relevant columns
    # TODO Impute DWELL_TIME with zeros???
    et_data.fillna(
        {
            "LengthCategory_normalized_IA_DWELL_TIME": 0,
            "POS_normalized_IA_DWELL_TIME": 0,
            "LengthCategory_normalized_IA_FIRST_FIXATION_DURATION": 0,
            "POS_normalized_IA_FIRST_FIXATION_DURATION": 0,
        },
        inplace=True,
    )

    return et_data
