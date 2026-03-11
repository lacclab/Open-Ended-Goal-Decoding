import importlib
from typing import List, Literal, Tuple, Union

import numpy as np
import torch
from sklearn import metrics
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import class_weight
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    RobertaConfig,
    RobertaModel,
)

import wandb
from src.configs.constants import PredMode
from src.configs.model_args.base_model_args import MLModelArgs
from src.configs.model_args.ml_model_specific_args.DummyClassifierMLArgs import (
    DummyClassifierMLArgs,
)
from src.configs.model_args.ml_model_specific_args.KNearestNeighborsMLArg import (
    KNearestNeighborsMLArgs,
)
from src.configs.model_args.ml_model_specific_args.LogisticRegressionMLArgs import (
    LogisticRegressionMLArgs,
)
from src.configs.model_args.ml_model_specific_args.SupportVectorMachineMLArgs import (
    SupportVectorMachineMLArgs,
)
from src.configs.model_args.ml_model_specific_args.XGBoostMLArgs import (
    XGBoostMLArgs,
)
from src.configs.tasks import GroupedPredCfg
from src.configs.trainers import TrainerML
from src.external_features_extractor import (
    feature_DWELL_TIME_WEIGHTED_PARAGRAPH_DOT_QUESTION_CLS_NO_CONTEXT,
    feature_QUESTION_RELEVANCE_SPAN_DOT_IA_DWELL_NO_CONTEXT,
)
from src.models.base_model import BatchData


class BaseMLModel:
    def __init__(self, model_args: "MLModelArgs", trainer_args: "TrainerML"):
        self.num_workers = trainer_args.num_workers
        self.use_eyes_only = model_args.prediction_config.use_eyes_only
        self.use_fixation_report = model_args.use_fixation_report
        self.class_names = list(model_args.prediction_config.class_names)
        self.num_classes = len(self.class_names)
        self.average: Literal["macro"] = "macro"
        self.validate_metrics: bool = False
        self.prediction_mode: PredMode = model_args.prediction_config.prediction_mode
        self.prediction_config = model_args.prediction_config
        self.task: Literal["binary", "multiclass"] = (
            "multiclass" if self.num_classes > 2 else "binary"
        )
        self.regime_names: list[str] = [
            "new_item",
            "new_subject",
            "new_item_and_subject",
            "all",
        ]  # This order is defined in the data module!
        if model_args.model_params.class_weights is not None:
            self.class_weights = torch.Tensor(model_args.model_params.class_weights)
            print(f"Using class weights: {self.class_weights}")
        else:
            self.class_weights = None
            print("Not using class weights")

        self._init_classifier(model_args)
        self.classless_accuracies = {}
        self.balanced_class_accuracies = {}
        self.stage_count = {}

        self.ia_features = model_args.ia_features

        #### features builder ###
        self.use_item_level_features: bool = (
            len(model_args.model_params.item_level_features_modes) > 0
        )
        self.use_DWELL_TIME_WEIGHTED_PARAGRAPH_DOT_QUESTION_CLS_NO_CONTEXT: bool = model_args.model_params.use_DWELL_TIME_WEIGHTED_PARAGRAPH_DOT_QUESTION_CLS_NO_CONTEXT
        self.use_QUESTION_RELEVANCE_SPAN_DOT_IA_DWELL_NO_CONTEXT: bool = (
            model_args.model_params.use_QUESTION_RELEVANCE_SPAN_DOT_IA_DWELL_NO_CONTEXT
        )

        self.bert_encoder_needed = np.any(
            [
                self.use_DWELL_TIME_WEIGHTED_PARAGRAPH_DOT_QUESTION_CLS_NO_CONTEXT,
                self.use_QUESTION_RELEVANCE_SPAN_DOT_IA_DWELL_NO_CONTEXT,
            ]
        )
        self.features_batch_size = trainer_args.features_batch_size
        self.feature_builder_device = "cpu"
        if self.bert_encoder_needed:
            # note that trainer_args.devices is the number of GPUs to use
            self.feature_builder_device = (
                "cuda" if torch.cuda.is_available() and trainer_args.devices else "cpu"
            )  #! overriding

            ## initialize the bert encoder ##
            # Word-Sequence Encoder
            encoder_config = RobertaConfig.from_pretrained(model_args.backbone)
            encoder_config.output_hidden_states = True
            # initiate Bert with pre-trained weights
            print("keeping Bert with pre-trained weights")
            self.bert_encoder: RobertaModel = RobertaModel.from_pretrained(
                model_args.backbone, config=encoder_config
            ).to(self.feature_builder_device)  # type: ignore

        self.acc_y_true_val = []
        self.acc_y_pred_val = []

        self.trial_level_feature_names: Union[None, list[str]] = None

    def _init_classifier(self, model_args) -> None:
        """
        Initialize the classifier.
        """
        # make pipeline from model_params.sklearn_pipline
        ## empty pipeline
        self.classifier = Pipeline([])
        for step_name, method_import_path in model_args.model_params.sklearn_pipeline:
            module_name, class_name = method_import_path.rsplit(".", 1)
            module = importlib.import_module(module_name)
            ClassObj = getattr(module, class_name)
            self.classifier.steps.append((step_name, ClassObj()))

        # set params
        print("Setting model params")
        model_args.model_params.init_sklearn_pipeline_params()
        self.classifier.set_params(**model_args.model_params.sklearn_pipeline_params)

    def shared_fit(self, dm) -> list[BatchData]:
        """
        Fit the model to the data.
        """
        print("Fitting model")
        train_dataloader = DataLoader(
            dm.train_dataset,
            batch_size=self.features_batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            pin_memory=True,
        )
        try:
            self.trial_level_feature_names = dm.train_dataset.trial_level_feature_names
        except AttributeError:
            print("No trial level feature names found in the training dataset.")

        train_batchs: list[BatchData] = self.unpack_data(train_dataloader)
        return train_batchs

    def predict(
        self, dataset
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """
        Predict the model on the data.
        """
        dev_dataloader = DataLoader(
            dataset,
            batch_size=self.features_batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            pin_memory=True,
        )
        dev_batchs: list[BatchData] = self.unpack_data(dev_dataloader)
        preds_list, probs_list = self.model_specific_predict(dev_batchs)
        y_true_list = []
        for dev_batch in tqdm(dev_batchs, desc="Feature extraction (pred)"):
            y_true_list.append(dev_batch.labels)

        ordered_preds_list, ordered_probs_list, ordered_y_true_list = [], [], []
        for preds, probs, y_true, batch in zip(
            preds_list, probs_list, y_true_list, dev_batchs
        ):
            # order the labels and logits
            if self.task == "multiclass":
                ordered_preds, ordered_probs = self.order_labels_logits(
                    probs, preds, batch.answer_mappings
                )
                ordered_y_true = self.order_labels(batch.labels, batch.answer_mappings)
            else:
                # copy preds, probs and y_true
                ordered_preds, ordered_probs, ordered_y_true = preds, probs, y_true
            ordered_preds_list.append(ordered_preds)
            ordered_probs_list.append(ordered_probs)
            ordered_y_true_list.append(ordered_y_true)

        preds = torch.cat(preds_list, dim=0)
        probs = torch.cat(probs_list, dim=0)
        y_true = torch.cat(y_true_list, dim=0)
        ordered_preds = torch.cat(ordered_preds_list, dim=0)
        ordered_probs = torch.cat(ordered_probs_list, dim=0)
        ordered_y_true = torch.cat(ordered_y_true_list, dim=0)

        return preds, probs, y_true, ordered_preds, ordered_probs, ordered_y_true

    def evaluate(self, eval_dataset, stage: str, validation_map: str) -> None:
        """
        Evaluate the model on the data.
        """
        self.stage = stage
        self.validation_map = validation_map

        (
            self.preds,
            self.probs,
            self.y_true,
            self.ordered_preds,
            self.ordered_probs,
            self.ordered_y_true,
        ) = self.predict(eval_dataset)

        if eval_dataset.prediction_mode == PredMode.PAIRED_BINARY_REREAD:
            # In this prediction mode, we want the metrics to be computed
            # with respect to the FR/RR labels and not the aggregated "which is which" labels
            unaggregated_preds = eval_dataset.unaggregate_preds_of_grouped_trials(
                aggregated_preds=self.preds,
                trial_group_ordered_keys_list=eval_dataset.trial_group_ordered_keys_list,
                trial_groupby_columns=eval_dataset.trial_groupby_columns,
                prediction_mode=eval_dataset.prediction_mode,
            )
            flattenned_unaggregated_preds = unaggregated_preds.flatten()

            self.preds = flattenned_unaggregated_preds
            self.ordered_preds = flattenned_unaggregated_preds
            self.y_true = eval_dataset.trial_groups_stacked_labels.flatten()
            self.ordered_y_true = eval_dataset.trial_groups_stacked_labels.flatten()
            # make the probabilities null
            self.probs = torch.zeros_like(self.preds)
            self.ordered_probs = torch.zeros_like(self.preds)

        if stage == "val":
            self.acc_y_true_val.append(self.ordered_y_true)
            self.acc_y_pred_val.append(self.ordered_preds)

        self._on_eval_end()

    def _on_eval_end(self) -> None:
        """
        Function to run at the end of evaluation.
        """
        assert self.preds is not None
        assert self.probs is not None
        assert self.y_true is not None
        assert self.ordered_preds is not None
        assert self.ordered_probs is not None
        assert self.ordered_y_true is not None

        # convert tensors to numpy
        self.preds = self.preds.numpy()
        self.probs = self.probs.numpy()
        self.y_true = self.y_true.numpy()
        self.ordered_preds = self.ordered_preds.numpy()
        self.ordered_probs = self.ordered_probs.numpy()
        self.ordered_y_true = self.ordered_y_true.numpy()

        self._log_metrics()

        # classless accuracy and balanced class accuracy
        self.classless_accuracies[self.validation_map] = metrics.accuracy_score(
            y_true=self.ordered_y_true,
            y_pred=self.ordered_preds,
        )
        self.balanced_class_accuracies[self.validation_map] = (
            metrics.balanced_accuracy_score(
                y_true=self.ordered_y_true,
                y_pred=self.ordered_preds,
            )
        )
        self.stage_count[self.validation_map] = len(self.ordered_y_true)

        (
            self.preds,
            self.probs,
            self.y_true,
            self.ordered_preds,
            self.ordered_probs,
            self.ordered_y_true,
        ) = (None, None, None, None, None, None)

    def _log_metrics(self) -> None:
        """
        Log the metrics of the evaluation.
        """
        # Log Confusion Matrices
        wandb.log(
            {
                f"Confusion_Matrix (Unordered)/{self.stage}_{self.validation_map}": wandb.plot.confusion_matrix(
                    preds=self.preds,
                    y_true=self.y_true,
                    class_names=self.class_names,
                    title=f"Confusion_Matrix (Unordered)/{self.stage}_{self.validation_map}",
                )
            }
        )
        wandb.log(
            {
                f"Confusion_Matrix (Ordered)/{self.stage}_{self.validation_map}": wandb.plot.confusion_matrix(
                    preds=self.ordered_preds,
                    y_true=self.ordered_y_true,
                    class_names=self.class_names,
                    title=f"Confusion_Matrix (Ordered)/{self.stage}_{self.validation_map}",
                )
            }
        )

        # Log ROC curve
        try:
            wandb.log(
                {
                    f"ROC_Curve (Unordered)/{self.stage}_{self.validation_map}": wandb.plot.roc_curve(
                        y_true=self.y_true,
                        y_probas=self.probs,
                        labels=self.class_names,
                        title=f"ROC_Curve (Unordered)/{self.stage}_{self.validation_map}",
                    )
                }
            )
            wandb.log(
                {
                    f"ROC_Curve (Ordered)/{self.stage}_{self.validation_map}": wandb.plot.roc_curve(
                        y_true=self.ordered_y_true,
                        y_probas=self.ordered_probs,
                        labels=self.class_names,
                        title=f"ROC_Curve (Ordered)/{self.stage}_{self.validation_map}",
                    )
                }
            )
        except TypeError:
            print("ROC curve not calculated!!")

        # per class metrics (Unordered)
        class_names_unordered = np.array(self.class_names)[np.unique(self.y_true)]
        self.per_class_metrics = metrics.classification_report(
            y_true=self.y_true,
            y_pred=self.preds,
            target_names=class_names_unordered,
            output_dict=True,
        )
        for class_name, metrics_dict in self.per_class_metrics.items():
            if isinstance(metrics_dict, dict):
                for metric_name, value in metrics_dict.items():
                    wandb.run.summary[
                        f"[Unordered] {metric_name}_{class_name}/{self.stage}_{self.validation_map}"
                    ] = value
            else:
                wandb.run.summary[
                    f"[Unordered] {class_name}/{self.stage}_{self.validation_map}"
                ] = metrics_dict

        # per class metrics (Ordered)
        class_names_ordered = np.array(self.class_names)[np.unique(self.ordered_y_true)]
        self.per_class_metrics = metrics.classification_report(
            y_true=self.ordered_y_true,
            y_pred=self.ordered_preds,
            target_names=class_names_ordered,
            output_dict=True,
        )
        for class_name, metrics_dict in self.per_class_metrics.items():
            if isinstance(metrics_dict, dict):
                for metric_name, value in metrics_dict.items():
                    wandb.run.summary[
                        f"[Ordered] {metric_name}_{class_name}/{self.stage}_{self.validation_map}"
                    ] = value
            else:
                wandb.run.summary[
                    f"[Ordered] {class_name}/{self.stage}_{self.validation_map}"
                ] = metrics_dict

    def on_stage_end(self) -> None:
        """
        Function to run at the end of a stage.
        """
        # Log classless accuracy
        if self.stage == "val":
            wandb.run.summary[f"Classless_Accuracy/{self.stage}_average"] = np.mean(
                list(self.classless_accuracies.values())
            )
            wandb.run.summary[f"Classless_Accuracy/{self.stage}_weighted_average"] = (
                np.average(
                    list(self.classless_accuracies.values()),
                    weights=list(self.stage_count.values()),
                )
            )

        for eval_regime, metric_val in self.classless_accuracies.items():
            wandb.run.summary[f"Balanced_Accuracy/{self.stage}_{eval_regime}"] = (
                metric_val
            )

        # Log balanced classless accuracy
        if self.stage == "val":
            wandb.run.summary[f"Balanced_Accuracy/{self.stage}_average"] = np.mean(
                list(self.balanced_class_accuracies.values())
            )
            wandb.run.summary[f"Balanced_Accuracy/{self.stage}_weighted_average"] = (
                np.average(
                    list(self.balanced_class_accuracies.values()),
                    weights=list(self.stage_count.values()),
                )
            )

        for eval_regime, metric_val in self.balanced_class_accuracies.items():
            wandb.run.summary[f"Balanced_Accuracy/{self.stage}_{eval_regime}"] = (
                metric_val
            )

        if self.stage == "val":
            all_val_y_true = torch.cat(self.acc_y_true_val)
            all_val_y_pred = torch.cat(self.acc_y_pred_val)

            classless_accuracy_all = metrics.accuracy_score(
                y_true=all_val_y_true, y_pred=all_val_y_pred
            )
            balanced_accuracy_all = metrics.balanced_accuracy_score(
                y_true=all_val_y_true, y_pred=all_val_y_pred
            )
            wandb.summary["Classless_Accuracy/val_all"] = classless_accuracy_all
            wandb.summary["Balanced_Accuracy/val_all"] = balanced_accuracy_all

        # empty caches
        self.classless_accuracies = {}
        self.balanced_class_accuracies = {}
        self.stage_count = {}

    def unpack_data(self, dataloader) -> list[BatchData]:
        # TODO This function exists almost as is in base_model.py. Think about making  it static and calling it from there.
        """
        Unpacks the batch into the different tensors.
        """
        data_list: list[BatchData] = []
        for batch in dataloader:
            data = BatchData()
            if self.use_eyes_only:
                if not self.use_fixation_report:
                    (
                        (data.eyes, data.trial_level_features),
                        data.labels,
                        data.batch_item_keys,
                        data.trial_groupby_columns,
                    ) = batch
                else:
                    (
                        (
                            data.eyes,
                            data.fixation_features,
                            data.fixation_pads,
                            data.scanpath,
                            data.scanpath_pads,
                            data.trial_level_features,
                        ),
                        data.labels,
                        data.batch_item_keys,
                        data.trial_groupby_columns,
                    ) = batch

            else:
                if not self.use_fixation_report:
                    (
                        (
                            data.input_ids,
                            data.input_masks,
                            data.eyes,
                            data.answer_mappings,
                            data.grouped_inversions,
                            data.question_ids,
                            data.question_masks,
                            data.paragraph_input_ids,
                            data.paragraph_input_masks,
                            data.trial_level_features,
                        ),
                        data.labels,
                        data.batch_item_keys,
                        data.trial_groupby_columns,
                    ) = batch
                else:
                    (
                        (
                            data.paragraph_input_ids,
                            data.paragraph_input_masks,
                            data.input_ids,
                            data.input_masks,
                            data.eyes,
                            data.answer_mappings,
                            data.fixation_features,
                            data.fixation_pads,
                            data.scanpath,
                            data.scanpath_pads,
                            data.inversions,
                            data.inversions_pads,
                            data.grouped_inversions,
                            data.trial_level_features,
                            data.question_ids_tensor,
                            data.question_masks,
                        ),
                        data.labels,
                        data.batch_item_keys,
                        data.trial_groupby_columns,
                    ) = batch

            data_list.append(data)
        return data_list

    def _features_builder(self, train_batch: BatchData) -> torch.Tensor:
        """
        Concatenate features for the model from different sources.
        """
        if train_batch.labels.ndim == 0:
            for key, value in train_batch.__dict__.items():
                if isinstance(value, torch.Tensor):
                    train_batch.__dict__[key] = value.unsqueeze(0)

        features_list = []
        if self.use_item_level_features:
            if train_batch.trial_level_features is not None:
                features_list.append(
                    train_batch.trial_level_features.squeeze(1).to(
                        self.feature_builder_device
                    )
                )
            else:
                raise ValueError("No trial level features found in the batch data.")
        if self.use_DWELL_TIME_WEIGHTED_PARAGRAPH_DOT_QUESTION_CLS_NO_CONTEXT:
            features_list.append(
                feature_DWELL_TIME_WEIGHTED_PARAGRAPH_DOT_QUESTION_CLS_NO_CONTEXT(
                    device=self.feature_builder_device,
                    bert_encoder=self.bert_encoder,
                    question_ids=train_batch.question_ids,  # type: ignore
                    question_masks=train_batch.question_masks,  # type: ignore
                    paragraph_ids=train_batch.paragraph_input_ids,  # type: ignore
                    paragraph_masks=train_batch.paragraph_input_masks,  # type: ignore
                    dwell_time_weights=train_batch.eyes[
                        ..., self.ia_features.index("IA_DWELL_TIME")
                    ],  # type: ignore
                ).to(self.feature_builder_device)
            )
        if self.use_QUESTION_RELEVANCE_SPAN_DOT_IA_DWELL_NO_CONTEXT:
            features_list.append(
                feature_QUESTION_RELEVANCE_SPAN_DOT_IA_DWELL_NO_CONTEXT(
                    device=self.feature_builder_device,
                    bert_encoder=self.bert_encoder,
                    question_ids=train_batch.question_ids,  # type: ignore
                    question_masks=train_batch.question_masks,  # type: ignore
                    paragraph_ids=train_batch.paragraph_input_ids,  # type: ignore
                    paragraph_masks=train_batch.paragraph_input_masks,  # type: ignore
                    dwell_time_weights=train_batch.eyes[
                        ..., self.ia_features.index("IA_DWELL_TIME")
                    ],  # type: ignore
                ).to(self.feature_builder_device)
            )
        assert len(features_list) > 0, "No features found for the model."
        features = torch.cat(features_list, dim=1)

        return features

    @staticmethod
    def order_labels_logits(
        logits: torch.Tensor, labels: torch.Tensor, answer_mapping: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Reorder labels and logits based on answer_mapping.
        """
        sorted_indices = answer_mapping.argsort(dim=1)
        ordered_logits = torch.gather(logits, 1, sorted_indices)
        ordered_label = answer_mapping[range(answer_mapping.shape[0]), labels]
        return ordered_label, ordered_logits

    @staticmethod
    def order_labels(
        labels: torch.Tensor, answer_mapping: torch.Tensor
    ) -> torch.Tensor:
        return answer_mapping[range(answer_mapping.shape[0]), labels]

    @staticmethod
    def order_logits(
        logits: torch.Tensor, answer_mapping: torch.Tensor
    ) -> torch.Tensor:
        sorted_indices = answer_mapping.argsort(dim=1)
        return torch.gather(logits, 1, sorted_indices)

    def _prepare_features_and_labels(
        self, batchs: list[BatchData], training: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare features and labels from a list of batches.
        """
        features_list: List[torch.Tensor] = []
        y_true_list: List[torch.Tensor] = []
        trial_groups_keys_list: List[np.ndarray] = []
        iterator = tqdm(batchs, desc="Feature extraction") if training else batchs
        for batch in iterator:
            features = self._features_builder(batch).to("cpu")

            #  The original batch_item_keys is (num_trials_in_each_trial_group, num_key_columns, num_groups_in_batch)
            if isinstance(self.prediction_config, GroupedPredCfg):
                trial_groups_keys_list.append(
                    np.transpose(np.array(batch.batch_item_keys), axes=(2, 0, 1))
                )
            else:
                trial_groups_keys_list.append(
                    np.transpose(np.array(batch.batch_item_keys), axes=(1, 0))
                )

            features_list.append(features)
            y_true_list.append(batch.labels)
        features = torch.cat(features_list, dim=0)
        y_true = torch.cat(y_true_list, dim=0)
        trial_groups_keys = np.concatenate(trial_groups_keys_list)

        trial_key_columns: List[str] = list(
            np.array(batchs[0].trial_groupby_columns)[:, 0]
        )

        return (
            features.numpy(),
            y_true.numpy(),
            trial_groups_keys,
            trial_key_columns,
        )

    def _predict_with_fallback(
        self, features: np.ndarray
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Try to use predict_proba, if not available use predict and convert to probabilities.
        """
        try:
            probs = torch.Tensor(self.classifier.predict_proba(features))
            preds = probs.argmax(dim=1)
        except AttributeError:
            # predict_proba not available
            preds = torch.Tensor(self.classifier.predict(features))
            probs = torch.zeros((len(preds), self.num_classes))
            probs[range(len(preds)), preds.int()] = 1
        return preds, probs

    def fit(self, dm) -> None:
        """
        Default shared_fit implementation.
        Most subclasses can use this unless they have special requirements.
        """
        train_batchs = self.shared_fit(dm)
        features, y_true, trial_groups_keys, trial_key_columns = (
            self._prepare_features_and_labels(train_batchs, training=True)
        )

        # if features has 4 dims, apply aggregation
        if isinstance(
            self.prediction_config, GroupedPredCfg
        ):  # why 4? see documentation of `aggregate_features_of_trial_groups``
            features = self.aggregate_features_of_trial_groups(
                features,
                trial_groups_keys,
                trial_key_columns,
            )

        self.classifier.fit(features, y_true)

    def model_specific_predict(
        self, dev_batchs: list[BatchData]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """
        Default predict implementation.
        Most subclasses can use this unless they have special requirements.
        """
        preds_list: list[torch.Tensor] = []
        probs_list: list[torch.Tensor] = []
        features_list = []
        for batch in dev_batchs:
            features = self._features_builder(batch).to("cpu").numpy()

            if isinstance(
                self.prediction_config, GroupedPredCfg
            ):  # why 4? see documentation of `aggregate_features_of_trial_groups``
                features = self.aggregate_features_of_trial_groups(
                    features,
                    #  The original batch_item_keys is (num_trials_in_each_trial_group, num_key_columns, num_groups_in_batch)
                    np.transpose(np.array(batch.batch_item_keys), axes=(2, 0, 1)),
                    list(np.array(batch.trial_groupby_columns)[:, 0]),
                )

            features_list.append(features)

        for features in features_list:
            preds, probs = self._predict_with_fallback(features)
            preds_list.append(preds)
            probs_list.append(probs)
        return preds_list, probs_list

    def aggregate_features_of_trial_groups(
        self,
        features: np.ndarray,
        trial_group_keys_list: np.ndarray,
        trial_key_columns: List[str],
    ) -> np.ndarray:
        """
        This function aggregates the features of the trials in the group.

        Attributes:
        features: np.ndarray - The features of the trials in all trial groups.
        trial_group_keys_list: List[List[Tuple]] - a list of lists (one list for each group of trials) of tuples each containing the keys of the trials in the group.
        trial_key_columns: List[str] - The columns that correspond to the KEYS OF THE TRIALS in the dataset.
        prediction_mode: PredMode
        """
        # In the case where we want to give a prediction for a group of trials (the dataset is ETDatasetGroupedTrials)
        # we need to aggregate the features of the trials in the group.
        # Features dim: (num_groups, num_trials_in_group, 1, num_features)
        try:
            features = features.squeeze(2)
        # except there is no dimension to squeeze
        except IndexError:
            print("No trial group dimension.. Check PredCfg and DataArgs")

        if self.prediction_mode in [
            PredMode.PAIRED_BINARY_SYNTHESIS_REREAD,
            PredMode.PAIRED_BINARY_REREAD,
            PredMode.PAIRED_CONSEC_SYNTHESIS_REREAD,
        ]:
            if features.shape[1] == 2:
                # concat features[:, 1, :] - features[:, 0, :], features[:, 1, :] and features[:, 0, :]
                features = np.concatenate(
                    [
                        features[:, 1, :] - features[:, 0, :],
                        features[:, 1, :],
                    ],
                    axis=1,
                )
        if self.prediction_mode == PredMode.PAIRED_CONSEC_REREAD:
            # Retrieve necessary data from the dataset
            # Identify the index of the 'reread' column in the trial group columns
            reread_index = trial_key_columns.index("repeated_reading_trial")

            # Initialize a list to store the computed feature differences
            # `features` has shape (num_samples, 2, 1, num_features)
            # Each element in trial_group_keys_list is a list of 2 tuples (not ordered)
            # Ensure features are computed as reread=0_features - reread=1_features
            feature_differences = []

            for i, group_keys in enumerate(trial_group_keys_list):
                # Find the indices of reread=0 and reread=1 trials
                is_reread_0 = int(group_keys[0][reread_index])
                is_reread_1 = int(group_keys[1][reread_index])

                if is_reread_0:
                    # smooth zeros with epsilon to avoid division by zero
                    # add 1+e-6 to all features
                    feature_differences.append(
                        np.concatenate(
                            [
                                features[i, 0, :] - features[i, 1, :],
                                features[i, 0, :],
                            ],
                            axis=1,
                        )
                    )
                elif is_reread_1:
                    feature_differences.append(
                        np.concatenate(
                            [
                                features[i, 1, :] - features[i, 0, :],
                                features[i, 1, :],
                            ],
                            axis=1,
                        )
                    )

            # Stack the computed differences into a single numpy array
            features = np.stack(feature_differences)

        return features


class LogisticRegressionMLModel(BaseMLModel):
    def __init__(
        self,
        model_args: LogisticRegressionMLArgs,
        trainer_args: TrainerML,
    ):
        super().__init__(model_args, trainer_args)


class DummyClassifierMLModel(BaseMLModel):
    def __init__(
        self,
        model_args: DummyClassifierMLArgs,
        trainer_args: TrainerML,
    ):
        super().__init__(model_args, trainer_args)

    def fit(self, dm) -> None:
        # Dummy classifier: generate zero features just for demonstration
        train_batchs = self.shared_fit(dm)
        features_list = []
        y_true_list = []
        for train_batch in train_batchs:
            features = torch.zeros((train_batch.labels.shape[0], 1)).to("cpu")
            features_list.append(features)
            y_true_list.append(train_batch.labels)

        features = torch.cat(features_list, dim=0).numpy()
        y_true = torch.cat(y_true_list, dim=0).numpy()
        self.classifier.fit(features, y_true)

    def model_specific_predict(
        self, dev_batchs: list[BatchData]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        preds_list: list[torch.Tensor] = []
        probs_list: list[torch.Tensor] = []
        for dev_batch in dev_batchs:
            features = torch.zeros((dev_batch.labels.shape[0], 1)).to("cpu").numpy()
            preds, probs = self._predict_with_fallback(features)
            preds_list.append(preds)
            probs_list.append(probs)
        return preds_list, probs_list


class KNearestNeighborsMLModel(BaseMLModel):
    def __init__(
        self,
        model_args: KNearestNeighborsMLArgs,
        trainer_args: TrainerML,
    ):
        super().__init__(model_args, trainer_args)


class SupportVectorMachineMLModel(BaseMLModel):
    def __init__(
        self,
        model_args: SupportVectorMachineMLArgs,
        trainer_args: TrainerML,
    ):
        super().__init__(model_args, trainer_args)


class XGBoostMLModel(BaseMLModel):
    def __init__(
        self,
        model_args: XGBoostMLArgs,
        trainer_args: TrainerML,
    ):
        super().__init__(model_args, trainer_args)
        self.pca_explained_variance_ratio_threshold = (
            model_args.pca_explained_variance_ratio_threshold
        )
        self.pca = None
        self.label_encoder = (
            LabelEncoder()
        )  # TODO Generalize to all models in the case of non binary labels?

    def _apply_pca(self, features: np.ndarray) -> np.ndarray:
        from sklearn.decomposition import PCA

        if self.pca is None:
            self.pca = PCA(n_components=self.pca_explained_variance_ratio_threshold)
            features = self.pca.fit_transform(features)
            explained_variance = self.pca.explained_variance_ratio_.sum()
            # check if wandb is available
            if wandb.run is not None:
                wandb.log({"PCA_explained_variance": explained_variance})
                wandb.log({"PCA_num_components": self.pca.n_components_})
        else:
            features = self.pca.transform(features)
        return features

    def fit(self, dm) -> None:
        train_batchs = self.shared_fit(dm)
        features, y_true, trial_groups_keys, trial_key_columns = (
            self._prepare_features_and_labels(train_batchs, training=True)
        )

        # if features has 4 dims, apply aggregation
        if isinstance(
            self.prediction_config, GroupedPredCfg
        ):  # why 4? see documentation of `aggregate_features_of_trial_groups``
            features = self.aggregate_features_of_trial_groups(
                features,
                trial_groups_keys,
                trial_key_columns,
            )

        y_true = self.label_encoder.fit_transform(y_true)

        if len(np.unique(y_true)) > 2:
            raise ValueError("For now, XGBoost only supports binary classification.")

        if self.pca_explained_variance_ratio_threshold < 1.0:
            features = self._apply_pca(features)

        classes_weights = class_weight.compute_sample_weight("balanced", y=y_true)
        print("Actually it is using class weights")
        print(
            "self.classifier.shared_fit(features, y_true, clf__sample_weight=classes_weights)"
        )
        self.classifier.fit(features, y_true, clf__sample_weight=classes_weights)
        print("fitting done")

    def model_specific_predict(
        self, dev_batchs: list[BatchData]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        preds_list: list[torch.Tensor] = []
        probs_list: list[torch.Tensor] = []
        features_list = []
        for batch in dev_batchs:
            features = self._features_builder(batch).to("cpu").numpy()
            # if features has 4 dims, apply aggregation
            if isinstance(
                self.prediction_config, GroupedPredCfg
            ):  # why 4? see documentation of `aggregate_features_of_trial_groups``
                features = self.aggregate_features_of_trial_groups(
                    features,
                    #  The original batch_item_keys is (num_trials_in_each_trial_group, num_key_columns, num_groups_in_batch)
                    np.transpose(np.array(batch.batch_item_keys), axes=(2, 0, 1)),
                    list(np.array(batch.trial_groupby_columns)[:, 0]),
                )
            if self.pca_explained_variance_ratio_threshold < 1.0:
                features = self._apply_pca(features)
            features_list.append(features)

        for features in features_list:
            # XGBoost model might return raw scores.
            # Using fallback method:
            # Here we assume classifier.predict gives probability for binary classification
            # (If not, adjust accordingly)
            # By default from above logic:
            preds, probs = self._predict_with_fallback(features)
            preds = torch.Tensor(self.label_encoder.inverse_transform(preds))
            # For binary classification, if the classifier outputs raw scores,
            # you might need to convert them to probabilities manually.
            # Adjust as needed.

            preds_list.append(preds)
            probs_list.append(probs)

        return preds_list, probs_list

    def _log_metrics(self):
        super()._log_metrics()
        if self.trial_level_feature_names is not None:
            wandb.log(
                {
                    "Feature_names": self.trial_level_feature_names,
                }
            )

        # if self.trial_level_feature_names is not None:
        #     for importance_type in ["cover", "gain"]:
        #         importance_pairs = list(
        #             zip(
        #                 self.trial_level_feature_names,
        #                 list(
        #                     np.round(
        #                         list(
        #                             self.classifier.named_steps["clf"]
        #                             .get_booster()
        #                             .get_score(importance_type=importance_type)
        #                             .values()
        #                         ),
        #                         3,
        #                     )
        #                 ),
        #             )
        #         )
        #         importance_table = wandb.Table(
        #             data=importance_pairs, columns=["Feature", "Importance Score"]
        #         )
        #         wandb.log(
        #             {
        #                 f"Variable Importance - {importance_type}": wandb.plot.bar(
        #                     importance_table,  # type: ignore
        #                     "Feature",
        #                     f"Importance Score - {importance_type}",
        #                     title=f"Variable Importance - {importance_type}",
        #                 )
        #             }  # type: ignore
        #         )
