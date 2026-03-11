"""base_roberta.py - Base class for MAG and RoBERTeye models.
See 1. On the Stability of Fine-tuning BERT: Misconceptions, Explanations, and Strong Baselines:
https://www.semanticscholar.org/reader/8b9d77d5e52a70af37451d3db3d32781b83ea054 for parameters
"""

import torch
from pytorch_metric_learning import losses
from transformers import get_linear_schedule_with_warmup

from src.configs.constants import (
    DataRepresentation,
    ModelNames,
    PredMode,
)
from src.configs.model_args.model_specific_args.MAGArgs import MAG
from src.configs.model_args.model_specific_args.PostFusionArgs import PostFusion
from src.configs.model_args.model_specific_args.RoBERTeyeArgs import Roberteye
from src.configs.trainers import Base
from src.models.base_model import BaseModel


class BaseMultiModalRoberta(BaseModel):
    """
    Model for Multiple Choice Question Answering and question prediction tasks.

    Args:
        model_args (Roberteye | MAG | PostFusion): Model arguments.
        trainer_args (Base): Trainer arguments.
    """

    def __init__(
        self,
        model_args: Roberteye | MAG | PostFusion,
        trainer_args: Base,
    ):
        super().__init__(model_args, trainer_args)

        self.model_args = model_args
        self.preorder = model_args.preorder
        self.warmup_proportion = trainer_args.warmup_proportion

        print(f"##### Preorder labels: {self.preorder} #####")
        if self.model_args.add_contrastive_loss:
            self.cl_alpha = 1
            self.cl_memory_size = 1024
            self.cl_temperature = 0.07
            self.contrastive_loss = losses.CrossBatchMemory(
                loss=losses.NTXentLoss(temperature=self.cl_temperature),
                embedding_size=model_args.contrastive_loss_embd_dim,
                memory_size=self.cl_memory_size,
            )
            print(f"##### Contrastive loss added with alpha: {self.cl_alpha} #####")
            print(f"##### Contrastive loss memory size: {self.cl_memory_size} #####")
            print(f"##### Contrastive loss temperature: {self.cl_temperature} #####")
            print(f"##### Contrastive loss embedding size: {model_args.text_dim} #####")
        self.save_hyperparameters()

    def forward(
        self,
        input_ids,
        attention_mask,
        labels,
        gaze_features,
        gaze_positions,
        eye_token_type_ids=None,
        **kwargs,
    ):
        """
        Forward pass of the model.

        Args:
            input_ids (torch.Tensor): Input IDs.
            attention_mask (torch.Tensor): Attention mask.
            labels (torch.Tensor): Labels.
            gaze_features (torch.Tensor): Gaze features.
            gaze_positions (torch.Tensor): Gaze positions.
            eye_token_type_ids (torch.Tensor, optional): Eye token type IDs. Defaults to None.

        Returns:
            torch.Tensor: Model output.
        """
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            gaze_features=gaze_features,
            gaze_positions=gaze_positions,
            # eye_token_type_ids=eye_token_type_ids,
            **kwargs,
        )

    def process_labels_if_needed(self, batch_data):
        """
        Process labels or answer mapping if prediction_mode is about answers.

        Args:
            batch_data (BatchData): Batch data.

        Returns:
            BatchData: Processed batch data.
        """
        if self.prediction_mode in (
            PredMode.CORRECT_ANSWER,
            PredMode.CHOSEN_ANSWER,
            PredMode.QUESTION_LABEL,
            PredMode.QUESTION_n_CONDITION,
            PredMode.IS_LONELY_QUESTION,
            PredMode.SAME_CS_QUESTION,
        ):
            assert batch_data.answer_mappings is not None, (
                "answer_mappings must be present in these prediction modes"
            )
            if self.preorder:
                # If self.preorder is True, transform labels accordingly
                batch_data.labels = batch_data.answer_mappings[
                    range(batch_data.answer_mappings.shape[0]),
                    batch_data.labels,
                ]
        return batch_data

    def process_reread_masks_if_needed(self, batch_data):
        """
        Process attention masks/grouped_inversions for REREAD and REREAD_CONSEC
        if fixation_report is in use.

        Args:
            batch_data (BatchData): Batch data.

        Returns:
            tuple: Processed batch data and actual needed eye padding length.
        """
        original_seq_len_with_padding = batch_data.grouped_inversions.shape[-2]
        # How much pad do we actually need from the start
        actual_needed_eye_padding_len = (
            batch_data.input_masks[:, :-original_seq_len_with_padding]
            .sum(dim=-1)
            .max()
            .int()
            .item()
        )

        accumulative_attention_mask = torch.zeros(
            size=(
                batch_data.input_masks.shape[0],
                actual_needed_eye_padding_len + self.model_args.max_seq_len,
            ),
            device=batch_data.input_masks.device,
        )
        # Fill in the eye portion
        accumulative_attention_mask[:, :actual_needed_eye_padding_len] = (
            batch_data.input_masks[:, :actual_needed_eye_padding_len]
        )

        # Fill in the text portion
        accumulative_attention_mask[:, -self.model_args.max_seq_len :] = (
            batch_data.input_masks[:, -self.model_args.max_seq_len :]
        )

        # Update the batch_data with the new mask
        batch_data.input_masks = accumulative_attention_mask

        # Truncate grouped_inversions
        batch_data.grouped_inversions = batch_data.grouped_inversions[
            :, :actual_needed_eye_padding_len, :
        ]

        return batch_data, actual_needed_eye_padding_len

    def process_paired_reread_masks_if_needed(self, batch_data):
        """
        Handle mask logic for the "paired" reread modes, i.e. PAIRED_BINARY_REREAD, etc.

        Args:
            batch_data (BatchData): Batch data.

        Returns:
            tuple: Processed batch data, actual needed eye padding length, and eye token type IDs.
        """
        # Use only the first item in the group for input_ids
        batch_data.input_ids = batch_data.input_ids[:, 0, :]
        if self.model_args.use_fixation_report:
            num_of_trials_in_group = batch_data.fixation_features.shape[1]
            original_seq_len_with_padding = batch_data.grouped_inversions.shape[-2]

            actual_needed_eye_padding_len = (
                batch_data.input_masks[:, :, :-original_seq_len_with_padding]
                .sum(dim=-1)
                .max()
                .int()
                .item()
            )

            accumulative_attention_mask = torch.zeros(
                size=(
                    batch_data.input_masks.shape[0],
                    num_of_trials_in_group * actual_needed_eye_padding_len
                    + self.model_args.max_seq_len,
                ),
                device=batch_data.input_masks.device,
            )
            eye_token_type_ids = torch.zeros(
                size=(
                    batch_data.input_masks.shape[0],
                    num_of_trials_in_group * actual_needed_eye_padding_len,
                ),
                device=batch_data.input_masks.device,
            )

            # Fill in the new attention mask
            for batch_num in range(batch_data.input_masks.shape[0]):
                for i in range(num_of_trials_in_group):
                    accumulative_attention_mask[
                        batch_num,
                        i * actual_needed_eye_padding_len : (i + 1)
                        * actual_needed_eye_padding_len,
                    ] = batch_data.input_masks[
                        batch_num, i, :actual_needed_eye_padding_len
                    ]

                    # Token type ids
                    eye_token_type_ids[
                        batch_num,
                        i * actual_needed_eye_padding_len : (i + 1)
                        * actual_needed_eye_padding_len,
                    ] = i + 1  # assuming 0 is kept for text (see )

            # convert to Long
            eye_token_type_ids = eye_token_type_ids.type(torch.long)

            # Text portion (assume text is same for all trials in group)
            accumulative_attention_mask[:, -self.model_args.max_seq_len :] = (
                batch_data.input_masks[:, 0, -self.model_args.max_seq_len :]
            )

            batch_data.input_masks = accumulative_attention_mask

            # Flatten grouped_inversions
            batch_data.grouped_inversions = torch.flatten(
                batch_data.grouped_inversions[:, :, :actual_needed_eye_padding_len, :],
                start_dim=1,
                end_dim=2,
            )
        else:
            # No fixation report => just reduce to the first item
            actual_needed_eye_padding_len = None
            eye_token_type_ids = None
            batch_data.input_masks = batch_data.input_masks[:, 0, :]
            batch_data.grouped_inversions = batch_data.grouped_inversions[:, 0, :]

        return batch_data, actual_needed_eye_padding_len, eye_token_type_ids

    def finalize_eye_data(self, batch_data, actual_needed_eye_padding_len: int | None):
        """
        Set the final gaze_features, gaze_positions, and attention_mask
        based on whether we use fixation reports or not.

        Args:
            batch_data (BatchData): Batch data.
            actual_needed_eye_padding_len (int | None): Actual needed eye padding length.

        Returns:
            tuple: Gaze features, gaze positions, and attention mask.
        """
        if self.model_args.use_fixation_report:
            assert batch_data.fixation_features is not None, (
                "fixation_features must be present if using fixation_report"
            )

            # Determine gaze_features / positions
            if self.prediction_mode in (
                PredMode.PAIRED_BINARY_REREAD,
                PredMode.PAIRED_CONSEC_REREAD,
                PredMode.PAIRED_BINARY_SYNTHESIS_REREAD,
                PredMode.PAIRED_CONSEC_SYNTHESIS_REREAD,
            ):
                assert actual_needed_eye_padding_len is not None, (
                    "actual_needed_eye_padding_len must be present"
                )
                # Already flattened in process_paired_reread_masks_if_needed
                gaze_positions = batch_data.grouped_inversions
                # Flatten fixation_features similarly
                # We'll assume we had actual_needed_eye_padding_len in scope.
                # For clarity, store it on the batch_data if you want re-use
                # or recompute if needed.
                gaze_features = torch.flatten(
                    batch_data.fixation_features[
                        :, :, :actual_needed_eye_padding_len, :
                    ],
                    start_dim=1,
                    end_dim=2,
                )
            elif self.prediction_mode in (PredMode.REREAD_CONSEC, PredMode.REREAD):
                assert actual_needed_eye_padding_len is not None, (
                    "actual_needed_eye_padding_len must be present"
                )
                gaze_positions = batch_data.grouped_inversions
                gaze_features = batch_data.fixation_features[
                    :, :actual_needed_eye_padding_len, :
                ]
            else:
                # Default case if no special slicing
                gaze_positions = batch_data.grouped_inversions
                gaze_features = batch_data.fixation_features

            attention_mask = batch_data.input_masks

        else:
            # No fixation report => we must have eyes instead
            assert batch_data.eyes is not None
            assert batch_data.input_ids is not None

            if self.prediction_mode in (
                PredMode.PAIRED_BINARY_REREAD,
                PredMode.PAIRED_CONSEC_REREAD,
                PredMode.PAIRED_BINARY_SYNTHESIS_REREAD,
                PredMode.PAIRED_CONSEC_SYNTHESIS_REREAD,
            ):
                # Example: if you want to combine or transform the pairs
                batch_data.eyes = torch.cat(
                    [
                        batch_data.eyes[:, 1, :, :],
                        batch_data.eyes[:, 0, :, :] - batch_data.eyes[:, 1, :, :],
                    ],
                    dim=-1,
                )

            gaze_features = batch_data.eyes
            gaze_positions = batch_data.grouped_inversions
            attention_mask = batch_data.input_masks

        # If we do NOT want to prepend_eye_data for ROBERTEYE_MODEL, set them to None
        if (
            not self.model_args.model_params.prepend_eye_data
            and self.model_args.model_params.model_name == ModelNames.ROBERTEYE_MODEL
        ):
            gaze_features = None
            gaze_positions = None

        return gaze_features, gaze_positions, attention_mask

    def shared_step(
        self, batch: list
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Shared step for training, validation, and testing.

        Args:
            batch (list): Batch data.

        Returns:
            tuple: Ordered labels, loss, ordered logits, labels, and logits.
        """
        # 1. Unpack the batch
        batch_data = self.unpack_batch(batch)

        # 2. Process labels if needed
        batch_data = self.process_labels_if_needed(batch_data)

        # 3. Process different modes that affect input_masks/grouped_inversions
        eye_token_type_ids = (
            None  # if it will stay None, it will be created automatically later
        )
        if (
            self.prediction_mode in [PredMode.REREAD_CONSEC, PredMode.REREAD]
            and self.model_args.use_fixation_report
        ):
            batch_data, actual_needed_eye_padding_len = (
                self.process_reread_masks_if_needed(batch_data)
            )
        elif self.prediction_mode in (
            PredMode.PAIRED_BINARY_REREAD,
            PredMode.PAIRED_CONSEC_REREAD,
            PredMode.PAIRED_BINARY_SYNTHESIS_REREAD,
            PredMode.PAIRED_CONSEC_SYNTHESIS_REREAD,
        ):
            batch_data, actual_needed_eye_padding_len, eye_token_type_ids = (
                self.process_paired_reread_masks_if_needed(batch_data)
            )
        else:
            actual_needed_eye_padding_len = None

        # Safety checks
        assert batch_data.input_masks is not None, "input_masks cannot be None"
        assert batch_data.grouped_inversions is not None, (
            "grouped_inversions cannot be None"
        )

        # 4. Finalize eye/gaze data
        gaze_features, gaze_positions, attention_mask = self.finalize_eye_data(
            batch_data, actual_needed_eye_padding_len
        )

        labels = batch_data.labels

        output = self(
            input_ids=batch_data.input_ids,
            attention_mask=attention_mask,
            labels=labels,
            gaze_features=gaze_features,
            gaze_positions=gaze_positions,
            output_hidden_states=True,
            eye_token_type_ids=eye_token_type_ids,
        )

        logits = output.logits

        if (
            self.prediction_mode
            in (
                PredMode.CHOSEN_ANSWER,
                PredMode.QUESTION_LABEL,
                PredMode.QUESTION_n_CONDITION,
            )
            and not self.preorder
        ):
            assert batch_data.answer_mappings is not None
            ordered_labels, ordered_logits = self.order_labels_logits(
                logits=logits, labels=labels, answer_mapping=batch_data.answer_mappings
            )
        elif self.prediction_mode in [PredMode.IS_LONELY_QUESTION]:
            # max logits of coupled1 and coupled2
            logits = torch.stack(
                [logits[:, 0], torch.max(logits[:, 1], logits[:, 2])], dim=1
            )
            batch_data.answer_mappings = batch_data.answer_mappings[:, :2]

            ordered_labels, ordered_logits = self.order_labels_logits(
                logits=logits,
                labels=labels,
                answer_mapping=batch_data.answer_mappings,
            )
        elif self.prediction_mode in [PredMode.SAME_CS_QUESTION]:
            ordered_labels, ordered_logits = self.order_labels_logits(
                logits=logits,
                labels=labels,
                answer_mapping=batch_data.answer_mappings,
            )
        else:
            ordered_labels = labels
            ordered_logits = logits

        if self.class_weights is not None:
            loss = self.calculate_weighted_loss(
                logits=logits, labels=labels, ordered_labels=ordered_labels
            )
        else:
            loss = output.loss

        if self.model_args.add_contrastive_loss:
            if (
                self.model_args.model_params.concat_or_duplicate
                == DataRepresentation.DUPLICATE
            ):
                pred_indices = [
                    label + self.num_classes * i
                    for i, label in enumerate(torch.argmax(logits, dim=1))
                ]
                last_hidden = output.hidden_states[-1][pred_indices, 0, :]
            else:
                last_hidden = output.hidden_states[-1][:, 0, :]
            contrastive_loss = self.contrastive_loss(last_hidden, ordered_labels)
            loss += self.cl_alpha * contrastive_loss
        return ordered_labels, loss, ordered_logits, labels, logits

    def configure_optimizers(self):
        """
        Configure the optimizer and learning rate scheduler.

        Returns:
            tuple: Optimizer and learning rate scheduler.
        """
        # Define the optimizer
        assert self.warmup_proportion is not None
        stepping_batches = self.trainer.estimated_stepping_batches

        # Copied from bert
        param_optimizer = list(self.named_parameters())

        # hack to remove pooler, which is not used
        # thus it produce None grad that break apex
        param_optimizer = [n for n in param_optimizer if "pooler" not in n[0]]

        no_decay = ["bias", "LayerNorm.bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [
                    p for n, p in param_optimizer if not any(nd in n for nd in no_decay)
                ],
                "weight_decay": 0.1,
            },
            {
                "params": [
                    p for n, p in param_optimizer if any(nd in n for nd in no_decay)
                ],
                "weight_decay": 0.0,
            },
        ]

        optimizer = torch.optim.AdamW(
            optimizer_grouped_parameters,
            lr=self.learning_rate,
            betas=(0.9, 0.98),
            eps=1e-6,
        )
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(stepping_batches * self.warmup_proportion),
            num_training_steps=stepping_batches,
        )
        return [optimizer], [{"scheduler": scheduler, "interval": "step"}]
