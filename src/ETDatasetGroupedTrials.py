"""This module contains a dataset classes for the case where we want to group together trials for giving a prediction more than one trial."""

import warnings
from functools import partial
from typing import List, Tuple, Union

import torch
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from torch.utils.data import TensorDataset as TorchTensorDataset

from src.configs.main_config import Args
from src.configs.tasks import PredMode
from src.ETDataset import ETDataset
from src.TextDataSet import TextDataSet

warnings.simplefilter(action="ignore", category=FutureWarning)
import pandas as pd  # noqa: E402


class ETDatasetGroupedTrials(ETDataset):
    def __init__(
        self,
        cfg: Args,
        ia_data: pd.DataFrame,
        fixation_data: Union[pd.DataFrame, None],
        text_data: TextDataSet,
        ia_scaler: Union[MinMaxScaler, RobustScaler, StandardScaler],
        fixation_scaler: Union[MinMaxScaler, RobustScaler, StandardScaler, None],
        trial_features_scaler: Union[MinMaxScaler, RobustScaler, StandardScaler, None],
        create_trial_groups_by_cols: List[str],
        regime_name: str = "",
        set_name: str = "",
        sort_trials_within_group_by: List[str] | None = None,
    ):
        super().__init__(
            cfg=cfg,
            ia_data=ia_data,
            fixation_data=fixation_data,
            text_data=text_data,
            ia_scaler=ia_scaler,
            fixation_scaler=fixation_scaler,
            trial_features_scaler=trial_features_scaler,
            regime_name=regime_name,
            set_name=set_name,
        )

        self.create_trial_groups_by_cols = create_trial_groups_by_cols
        self.sort_trials_within_group_by = sort_trials_within_group_by

        groups_of_trials: Tuple[
            Tuple[List[List[int]]], List[List[Tuple[Union[str, int]]]]
        ] = self.get_groups_of_trials(
            ordered_key_list=self.ordered_key_list,
            trial_groupby_columns=self.trial_groupby_columns,
            create_trial_groups_by_cols=create_trial_groups_by_cols,
            sort_trials_within_group_by=self.sort_trials_within_group_by,
        )
        self.trial_group_indices_in_ordered_key_list: List[List[int]] = (
            groups_of_trials[0]
        )
        # assert that the number of trials in each group is the same
        assert (
            len({len(group) for group in self.trial_group_indices_in_ordered_key_list})
            == 1
        ), "The number of trials in each group must be the same!!"

        self.trial_group_ordered_keys_list: List[List[Tuple[str]]] = groups_of_trials[1]

        # self.features is a TorchDataset with a first dimension equal to the number of trials (length of self.ordered_key_list)
        # TorchDataset is full of tuples, where each tuple consists of tensors with the length of max_seq_length
        # stach the pairs to create tuples where the first dimension is 2 (the number of trials in a group) and the second dimension is the max_seq_length
        # Create a new TorchDataset
        stacked_features_dict = {i: [] for i in range(len(self.features[0]))}
        stacked_labels = []
        for group_trial_indices in self.trial_group_indices_in_ordered_key_list:
            group_features = [self.features[i] for i in group_trial_indices]
            grouped_labels = [self.labels[i] for i in group_trial_indices]
            # for each entry in the group_features, stack the tensors in the tuple
            group_features_stacked = tuple(
                [torch.stack(t) for t in zip(*group_features)]
            )
            grouped_labels_stacked = torch.stack(grouped_labels)

            for i, feature in enumerate(group_features_stacked):
                stacked_features_dict[i].append(feature)
            stacked_labels.append(grouped_labels_stacked)
        # now stack the features in the dict
        trial_groups_stacked_features = {
            i: torch.stack(stacked_features_dict[i])
            for i in stacked_features_dict.keys()
        }

        # create a TorchDataset from the list of tuples
        # Now instead of each feature set of sample being (, max_seq_length),
        # each feature set of sample is (<num_trials_in_a_group>, max_seq_length)
        self.trial_groups_stacked_features = TorchTensorDataset(
            *list(trial_groups_stacked_features.values())
        )
        self.trial_groups_stacked_labels = torch.stack(stacked_labels)
        self.aggregated_grouped_labels = self.aggregate_labels_of_grouped_trials(
            labels=self.trial_groups_stacked_labels,
            trial_group_ordered_keys_list=self.trial_group_ordered_keys_list,
            trial_groupby_columns=self.trial_groupby_columns,
            prediction_mode=cfg.model.prediction_config.prediction_mode,
        )

        self.labels_after_trial_grouping = (
            True  # Look into `count_and_log_labels` to see why it matters`
        )
        count_and_log_func = partial(
            self.count_and_log_labels,
            ia_data=ia_data,
            trial_groupby_columns=self.trial_groupby_columns,
            set_name=self.set_name,
        )

        count_and_log_func(
            labels=self.labels,
            regime_name=regime_name + "_raw",  # before trial grouping
        )

        count_and_log_func(
            labels=[
                str(tuple(label.tolist())) for label in self.trial_groups_stacked_labels
            ],
            regime_name=regime_name + "_grouped",  # after trial grouping
        )

        count_and_log_func(
            labels=self.aggregated_grouped_labels,
            regime_name=regime_name
            + "_aggregated",  # after trial grouping + aggregation to a single label
        )

    def __len__(self):
        return len(self.trial_groups_stacked_features)

    def __getitem__(self, idx):
        return (
            self.trial_groups_stacked_features[idx],
            self.aggregated_grouped_labels[idx],
            self.trial_group_ordered_keys_list[idx],
            self.trial_groupby_columns,
        )

    @staticmethod
    def get_groups_of_trials(
        ordered_key_list: List[Tuple[str]],
        trial_groupby_columns: List[
            str
        ],  # Columns needed to AGGREGATE DATA RECORDS TO A SINGLE TRIAL
        create_trial_groups_by_cols: List[
            str
        ],  # Columns needed to GROUP TRIALS TOGETHER
        sort_trials_within_group_by: List[str] | None = None,
    ) -> Tuple[Tuple[List[List[int]]], List[List[Tuple[Union[str, int]]]]]:
        """
        This function groups together trials based on the columns specified in create_trial_groups_by.
        It returns:
        1) A list of index lists, where each index list contains the indices of the trials in a group
        2) A list of key lists, where each key list contains the keys of the trials in a group
        """
        # assert that create_trial_groups_by is a subset of trial_identifier_cols
        assert set(create_trial_groups_by_cols).issubset(trial_groupby_columns), (
            "create_trial_groups_by must be a subset of trial_identifier_cols"
        )

        ordered_key_list_df = pd.DataFrame(
            ordered_key_list, columns=trial_groupby_columns
        )

        indices_of_trial_groups = ordered_key_list_df.groupby(
            create_trial_groups_by_cols
        ).apply(lambda x: list(x.index))
        # Now create 2 lists, one with the indices of the trials and the other with the corresponding keys
        groups_of_trials_indices = indices_of_trial_groups.values.tolist()

        keys_of_trial_groups = ordered_key_list_df.groupby(
            create_trial_groups_by_cols
        ).apply(lambda x: [tuple(t) for t in x.values])

        groups_of_trials_keys = keys_of_trial_groups.values.tolist()

        if sort_trials_within_group_by:
            sorted_groups_of_trials_indices = []
            sorted_groups_of_trials_keys = []
            for g_key, g_idx in zip(groups_of_trials_keys, groups_of_trials_indices):
                trial_groupby_columns_as_strings = list(
                    map(str, trial_groupby_columns)
                )  # * some are Fields and not str
                # Determine the sorting order based on the indices of groupby_columns_to_sort_by in groupby_columns
                # assert that all elements in sort_trials_within_group_by are in trial_groupby_columns
                assert set(trial_groupby_columns_as_strings).issubset(
                    trial_groupby_columns
                ), (
                    "If sort_trials_within_group_by is list[str], its elements must be a subset of trial_groupby_columns"
                )

                sort_order = [
                    trial_groupby_columns.index(col)
                    for col in trial_groupby_columns_as_strings
                ]
                # Sort g_key and g_idx based on the determined sort order
                g_key, g_idx = zip(
                    *sorted(
                        zip(g_key, g_idx),
                        key=lambda x: [
                            x[0][i] for i in sort_order
                        ],  # Sort by specified columns
                    )
                )
                sorted_groups_of_trials_indices.append(list(g_idx))
                sorted_groups_of_trials_keys.append(list(g_key))

            groups_of_trials_indices = sorted_groups_of_trials_indices
            groups_of_trials_keys = sorted_groups_of_trials_keys

        return groups_of_trials_indices, groups_of_trials_keys

    def aggregate_labels_of_grouped_trials(
        self,
        labels: torch.Tensor,
        trial_group_ordered_keys_list: List[List[Tuple[Union[int, str]]]],
        trial_groupby_columns: List[str],
        prediction_mode: PredMode,
    ):
        """
        This function aggregates the labels of the trials in a group.
        It returns a list of aggregated labels.

        Attributes:
        labels: torch.Tensor
            The labels of the trials in the dataset
        trial_group_ordered_keys_list: List[List[Tuple[str]]]
            A list of lists, where each list contains the keys of the trials in a group
        trial_groupby_columns: List[str]
            The columns needed to aggregate data records to a single trial
        """
        if prediction_mode == PredMode.PAIRED_BINARY_REREAD:
            # in this case the labels are [0,1] or [1,0] depending on the index of the first reading and repeated reading samples
            # 1 - Repeated reading, 0 - First reading
            # apply on each element along the first dimension
            aggregated_labels = torch.logical_not(labels[:, 0]).long()
        elif prediction_mode == PredMode.PAIRED_CONSEC_REREAD:
            # find the entryo of 'reread' in  trial_groupby_columns
            # labels are 0 if labels contain 11, otherwise 1
            eleven_in_labels = torch.any(labels == 11, dim=1)
            aggregated_labels = torch.logical_not(eleven_in_labels).long()
        elif prediction_mode in [
            PredMode.PAIRED_BINARY_SYNTHESIS_REREAD,
            PredMode.PAIRED_CONSEC_SYNTHESIS_REREAD,
        ]:
            # assert that
            assert (labels[:, 0] != labels[:, 1]).sum() == 0, (
                "The labels of the real and the synthesized readings must be the same in PAIRED_BINARY_SYNTHESIS_REREAD. ALTHOUGH SYNTHESIZED IS ALWAYS ORDINARY READING"
            )
            aggregated_labels = labels[:, 0]

        return aggregated_labels

    def unaggregate_preds_of_grouped_trials(
        self,
        aggregated_preds: torch.Tensor,
        trial_group_ordered_keys_list: List[List[Tuple[Union[int, str]]]],
        trial_groupby_columns: List[str],
        prediction_mode: PredMode,
    ) -> torch.Tensor:
        """
        This function unaggregates the labels of the trials in a group.
        It returns a tensor of unaggregated labels.

        Attributes:
        aggregated_labels: torch.Tensor
            The aggregated labels of the trials in the dataset
        trial_group_ordered_keys_list: List[List[Tuple[str]]]
            A list of lists, where each list contains the keys of the trials in a group
        trial_groupby_columns: List[str]
            The columns needed to aggregate data records to a single trial
        """
        unaggregated_preds = []

        for group_idx, group_keys in enumerate(trial_group_ordered_keys_list):
            if prediction_mode == PredMode.PAIRED_BINARY_REREAD:
                # meaning: in PAIRED_BINARY_REREAD, if the aggregated label
                # is 0, then the RR article is given first in the group.
                # if the aggregated label is 1, then the FR article is given first in the group.
                unaggregated_label = (
                    [0, 1] if aggregated_preds[group_idx] == 1 else [1, 0]
                )

                unaggregated_preds.append(unaggregated_label)
            else:
                raise ValueError(f"Prediction mode {prediction_mode} not supported")

        return torch.tensor(unaggregated_preds)
