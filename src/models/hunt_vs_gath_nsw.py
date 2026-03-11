"""
Author: Cfir Hadar
Created 06/03/2024

Objective: predict Hunting vs Gathering.

Method: starting with a list of IA (Interest Areas), devide it to non-overlapping
windows of size W (hyperparameter). For each window, calculate the average of
averaged fixations duration (AFD). Then multiply this average across all windows.
We denote this feature as NSSW (Nash Social Score for Windows).
    * Motivation: the idea is that the NSSW is maximized when the attention is
    uniformly distributed across windows. This is usually the case when the
    subject is in a state of Gathering. On the other hand, when the subject is
    in a state of Hunting, the NSSW is minimized, as the subject is focusing on
    a single window.
We then use the NSSW as a feature for logistic regression model.
"""

###############################################################################
#                               Imports                                       #
###############################################################################
import typing as T

import torch
import torch.nn.functional as F

from src.configs.model_args import HuntVsGathNSWArgs
from src.configs.trainers import BaseTrainerArgs
from src.models.base_model import BaseModel

###############################################################################


class HuntVsGathNSW(BaseModel):
    def __init__(self, model_args: HuntVsGathNSWArgs, trainer_args: BaseTrainerArgs):
        super().__init__(model_args, trainer_args)

        self.window_size = model_args.window_size

        # Logistic regression model
        self.logistic_regression = torch.nn.Linear(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logistic_regression(x))

    def calculate_NSSW(self, eyes: torch.Tensor) -> torch.Tensor:
        """
        Calculate the NSSW feature.

        Attributes:
        -----------
        eyes: torch.Tensor
            The eyes data: shape: (batch_size, No. IA_IDs, No. features=1)
        """

        # remove the stale dimension
        eyes = eyes.squeeze(-1)  # shape: (batch_size, No. IA_IDs)

        # for each batch, divide the IA to non-overlapping windows of size W
        # then calculate the average of averaged fixations duration (AFD) for each window
        # then multiply this average across all windows
        # We denote this feature as NSSW (Nash Social Score for Windows)

        # Calculate the number of padding elements needed
        padding = (
            self.window_size - eyes.size(1) % self.window_size
        ) % self.window_size

        # Pad the eyes tensor with values ignored by torch.nanmean
        eyes = F.pad(
            eyes, (0, padding), value=float("nan")
        )  # shape: (batch_size, No. IA_IDs + padding)

        windows = eyes.unfold(
            1, self.window_size, self.window_size
        )  # shape: (batch_size, No. windows, window_size)
        windows_AFD = windows.nanmean(dim=-1)  # shape: (batch_size, No. windows)
        nssw = windows_AFD.prod(dim=-1)  # shape: (batch_size,)

        return nssw

    def shared_step(
        self, batch: list
    ) -> T.Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        shared_step: This method should define the entire forward process.
        It should call the forward method, calculate the loss and metrics, and
        return ordered_label, loss, ordered_logits. See existing models for examples.
        """
        batch_data = self.unpack_batch(batch)

        labels = batch_data.labels
        eyes = batch_data.eyes  # shape: (batch_size, No. IA_IDs, No. features=1)
        assert eyes is not None

        # Calculate NSSW
        batch_nssw = self.calculate_NSSW(eyes).unsqueeze(1)  # [batch_size, 1]

        # pass forward
        logits = self(batch_nssw)  # [batch_size, 2]

        # loss (self.loss is defined in the BaseModel as CrossEntropyLoss)
        loss = self.loss(logits, labels)

        return labels, loss, logits
