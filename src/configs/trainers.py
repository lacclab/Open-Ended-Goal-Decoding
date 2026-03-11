"""
This module contains dataclasses for configuring trainers.

The module defines a hierarchy of configuration classes:
- `BaseTrainer`: The root configuration class with common attributes
- `TrainerDL`: Configuration for deep learning trainers, inheriting from BaseTrainer
- `TrainerML`: Configuration for machine learning trainers, inheriting from BaseTrainer

Each configuration class is defined using the `@dataclass` decorator and specifies
the relevant attributes and their default values.

The `@register_config` decorator is used to register the configuration classes with a
specific group defined by `ConfigName.TRAINER`.
"""

from dataclasses import dataclass, field
from typing import Any

from omegaconf import MISSING

from src.configs.constants import (
    Accelerators,
    ConfigName,
    MatmulPrecisionLevel,
    Precision,
    RunModes,
)
from src.configs.utils import register_config

GROUP = ConfigName.TRAINER


@dataclass
class BaseTrainer:
    """
    Base configuration class for all trainers.

    This class defines common attributes shared by both deep learning and machine learning trainers.

    Attributes:
        num_workers (int): Number of worker processes for data loading. Default is 10.
        profiler (str | None): Profiler to use ('simple', 'advanced', or None). Default is None.
        precision (Precision): Numerical precision for training. Default is Precision.THIRTY_TWO_TRUE.
        float32_matmul_precision (MatmulPrecisionLevel): Matrix multiplication precision level. Default is MatmulPrecisionLevel.HIGH.
        seed (int): Random seed for reproducibility. Default is 42.
        devices (Any): Device configuration for training. Default is 1.
        run_mode (RunModes): Mode for running the trainer (e.g., 'train', 'test', 'debug'). Default is RunModes.TRAIN.
        wandb_job_type (str): Type of job for Weights & Biases logging. Default is "MISSING".
        wandb_project (str): Weights & Biases project name. Default is "reading-comprehension-from-eye-movements".
        wandb_entity (str): Weights & Biases entity name. Default is "lacc-lab".
        wandb_notes (str): Additional notes for Weights & Biases logging. Default is an empty string.
        max_time (None | str): Maximum time allowed for training. Default is None (no limit).
    """

    num_workers: int = 10
    profiler: str | None = None
    precision: Precision = Precision.THIRTY_TWO_TRUE
    float32_matmul_precision: MatmulPrecisionLevel = MatmulPrecisionLevel.HIGH
    seed: int = 42
    devices: Any = 1
    run_mode: RunModes = RunModes.TRAIN
    wandb_job_type: str = "MISSING"
    wandb_project: str = "reading-comprehension-from-eye-movements"
    wandb_entity: str = "lacc-lab"
    wandb_notes: str = ""
    max_time: None | str = (
        None  # Interrupts at the *end* of an epoch if duration is larger than max_time.
    )

    def __post_init__(self):
        """
        Post-initialization hook to adjust attributes based on the run mode.

        If the run mode is set to 'debug', the number of workers is set to 0
        and the Weights & Biases job type is set to "debug".
        """
        if self.run_mode == RunModes.DEBUG:
            self.num_workers = 0
            self.wandb_job_type = "debug"


@dataclass
class TrainerDL(BaseTrainer):
    """
    Configuration class for deep learning trainers.

    Inherits from BaseTrainer and adds specific attributes for deep learning models.

    Attributes:
        warmup_proportion (float | None): Proportion of training steps for learning rate warmup. Default is None.
        max_epochs (int): Maximum number of training epochs. Must be specified by derived classes.
        weight_decay (float | None): Weight decay factor for regularization. Default is None.
        early_stopping_patience (int): Number of epochs to wait for improvement before early stopping. Default is 10.
        learning_rate (float): Learning rate for the optimizer. Must be specified by derived classes.
        gradient_clip_val (float | None): Gradient clipping value. Default is None.
        accelerator (Accelerators): Accelerator to use (e.g., 'cpu', 'gpu', 'tpu'). Default is Accelerators.AUTO.
        log_gradients (bool): Whether to log gradients. Default is False.
        do_fancy_sampling (bool): Whether to use fancy sampling. Default is False.
        samples_per_epoch (int): Number of samples per epoch when do_fancy_sampling is True. Default is -1.
        optimize_for_loss (bool): Whether to optimize for loss instead of metrics. Default is False.
    """

    warmup_proportion: float | None = None  #! not implemented in all models
    max_epochs: int = MISSING
    weight_decay: float | None = None  #! not implemented in all models
    early_stopping_patience: int = 10
    learning_rate: float = MISSING
    gradient_clip_val: float | None = None
    accelerator: Accelerators = Accelerators.AUTO
    log_gradients: bool = False
    do_fancy_sampling: bool = False  # TODO add to docs
    samples_per_epoch: int = -1  # Only used when do_fancy_sampling is True
    optimize_for_loss: bool = False


@dataclass
class TrainerML(BaseTrainer):
    """
    Configuration class for machine learning trainers.

    Inherits from BaseTrainer and adds specific attributes for machine learning models.

    Attributes:
        features_batch_size (int): Batch size for feature encoding. Default is 1024.
    """

    features_batch_size: int = 1024  # used for batch encoding for certain features


# For backward compatibility
Base = TrainerDL

# Register existing configs - keeping all the original classes that inherit from Base


@register_config(group=GROUP)
@dataclass
class Shubi(TrainerDL):
    """
    Configuration for Shubi's trainer.

    Inherits from TrainerDL.

    Attributes:
        num_workers (int): Number of worker processes for data loading. Default is 10.
        max_epochs (int): Maximum number of training epochs. Default is 10.
        learning_rate (float): Learning rate for the optimizer. Default is 1e-5.
        accelerator (Accelerators): Accelerator to use. Default is Accelerators.GPU.
        warmup_proportion (float): Proportion of training steps for learning rate warmup. Default is 0.06.
        early_stopping_patience (int): Number of epochs to wait for improvement before early stopping. Default is 5.
        do_fancy_sampling (bool): Whether to use fancy sampling. Default is True.
    """

    num_workers: int = 10
    max_epochs: int = 10
    learning_rate: float = 1e-5
    accelerator: Accelerators = Accelerators.GPU
    warmup_proportion: float = 0.06
    early_stopping_patience: int = 5
    do_fancy_sampling: bool = True


@register_config(group=GROUP)
@dataclass
class ReadingCompBase(TrainerDL):
    """
    Configuration for Shubi's trainer.

    Inherits from TrainerDL.

    Attributes:
        num_workers (int): Number of worker processes for data loading. Default is 8.
        max_epochs (int): Maximum number of training epochs. Default is 60.
        learning_rate (float): Learning rate for the optimizer. Default is 1e-5.
        warmup_proportion (float): Proportion of training steps for learning rate warmup. Default is 0.1.
        early_stopping_patience (int): Number of epochs to wait for improvement before early stopping. Default is 12.
        do_fancy_sampling (bool): Whether to use fancy sampling. Default is False.
    """

    num_workers: int = 8
    max_epochs: int = 60
    learning_rate: float = 1e-5
    warmup_proportion: float = 0.1
    early_stopping_patience: int = 12
    do_fancy_sampling: bool = False


@register_config(group=GROUP)
@dataclass
class IsCorrectSampling(ReadingCompBase):
    do_fancy_sampling: bool = True
    samples_per_epoch: int = (
        42_800 // 6
    )  # 42.8K corresponds to <1% not picking a specific sample given 4636 "A" samples.


@register_config(group=GROUP)
@dataclass
class Ahn(IsCorrectSampling):
    """
    Configuration for Ahn's trainer.

    Inherits from TrainerDL.

    Attributes:
        max_epochs (int): Maximum number of training epochs. Default is 1000.
        learning_rate (float): Learning rate for the optimizer. Default is 0.001.
        devices (list[int]): List of device IDs to use for training. Default is [2].
        early_stopping_patience (int): Number of epochs to wait for improvement before early stopping. Default is 50.
    """

    max_epochs: int = 1000
    learning_rate: float = 0.001
    early_stopping_patience: int = 50


@register_config(group=GROUP)
@dataclass
class BEyeLSTM(TrainerDL):
    """
    Configuration for BEyeLSTM trainer.

    Inherits from TrainerDL.

    Attributes:
        max_epochs (int): Maximum number of training epochs. Default is 100.
        learning_rate (float): Learning rate for the optimizer. Default is 0.001.
        early_stopping_patience (int): Number of epochs to wait for improvement before early stopping. Default is 20.
        gradient_clip_val (float): Gradient clipping value. Default is 1.0.
    """

    max_epochs: int = 100
    accelerator: Accelerators = Accelerators.GPU
    learning_rate: float = 0.001
    early_stopping_patience: int = 30
    samples_per_epoch: int = (
        42_800 // 6
    )  # 42.8K corresponds to <1% not picking a specific sample given 4636 "A" samples.

    do_fancy_sampling: bool = True
    num_workers: int = 10


@register_config(group=GROUP)
@dataclass
class Yoav(TrainerDL):
    """
    Configuration for Yoav's trainer.

    Inherits from TrainerDL.

    Attributes:
        max_epochs (int): Maximum number of training epochs. Default is 100.
        learning_rate (float): Learning rate for the optimizer. Default is 0.00003.
        devices (list[int]): List of device IDs to use for training. Default is [1].
        weight_decay (float): Weight decay factor for regularization. Default is 1e-4.
    """

    max_epochs: int = 100
    learning_rate: float = 0.00003
    devices: list[int] = field(default_factory=lambda: [1])
    weight_decay: float = 1e-4


@register_config(group=GROUP)
@dataclass
class Eyettention(IsCorrectSampling):
    """
    Configuration for Eyettention trainer.

    Inherits from TrainerDL.

    Attributes:
        max_epochs (int): Maximum number of training epochs. Default is 20.
        learning_rate (float): Learning rate for the optimizer. Default is 0.001.
        early_stopping_patience (int): Number of epochs to wait for improvement before early stopping. Default is 20.
    """

    learning_rate: float = 1e-3


## Cfir's Trainers ##
@register_config(group=GROUP)
@dataclass
class CfirRoBERTaEye(TrainerDL):
    """
    Configuration for Shubi's trainer.

    Inherits from TrainerDL.

    Attributes:
        num_workers (int): Number of worker processes for data loading. Default is 10.
        max_epochs (int): Maximum number of training epochs. Default is 40.
        learning_rate (float): Learning rate for the optimizer. Default is 1e-3.
        warmup_proportion (float): Proportion of training steps for learning rate warmup. Default is 0.06.
        early_stopping_patience (int): Number of epochs to wait for improvement before early stopping. Default is 30.
        do_fancy_sampling (bool): Whether to use fancy sampling. Default is False.
    """

    num_workers: int = 10
    max_epochs: int = 40
    learning_rate: float = 1e-3
    warmup_proportion: float = 0.06
    early_stopping_patience: int = 30
    do_fancy_sampling: bool = False


@register_config(group=GROUP)
@dataclass
class BinaryRereadRoBERTaEye(TrainerDL):
    """
    Configuration for Shubi's trainer.

    Inherits from TrainerDL.

    Attributes:
        num_workers (int): Number of worker processes for data loading. Default is 8.
        max_epochs (int): Maximum number of training epochs. Default is 30.
        learning_rate (float): Learning rate for the optimizer. Default is 0.00003.
        warmup_proportion (float): Proportion of training steps for learning rate warmup. Default is 0.06.
        early_stopping_patience (int): Number of epochs to wait for improvement before early stopping. Default is 5.
    """

    num_workers: int = 8
    wandb_project: str = "reread-decoding"
    max_epochs: int = 30
    learning_rate: float = 0.00003
    warmup_proportion: float = 0.06
    early_stopping_patience: int = 5
    # do_fancy_sampling: bool = True
    # samples_per_epoch: int = (
    #     42_800 // 6
    # )
    # gradient_clip_val = 1.0


@register_config(group=GROUP)
@dataclass
class CfirBEyeLSTM(TrainerDL):
    """
    Configuration for BEyeLSTM trainer.

    Inherits from TrainerDL.

    Attributes:
        max_epochs (int): Maximum number of training epochs. Default is 150.
        learning_rate (float): Learning rate for the optimizer. Default is 0.001.
        early_stopping_patience (int): Number of epochs to wait for improvement before early stopping. Default is 100.
        gradient_clip_val (float): Gradient clipping value. Default is 0.5.
        weight_decay (float): Weight decay factor for regularization. Default is 0.001.
    """

    max_epochs: int = 150
    learning_rate: float = 0.001
    early_stopping_patience: int = 100
    gradient_clip_val: float = 0.5
    weight_decay: float = 0.001


@register_config(group=GROUP)
@dataclass
class EyettentionCondPred(TrainerDL):
    """
    Configuration for Eyettention trainer.

    Inherits from TrainerDL.

    Attributes:
        max_epochs (int): Maximum number of training epochs. Default is 60.
        learning_rate (float): Learning rate for the optimizer. Default is 0.00003.
        early_stopping_patience (int): Number of epochs to wait for improvement before early stopping. Default is 20.
        gradient_clip_val (float): Gradient clipping value. Default is 1.0.
    """

    learning_rate: float = 0.00003
    max_epochs: int = 60
    early_stopping_patience: int = 20
    gradient_clip_val: float = 1.0


@register_config(group=GROUP)
@dataclass
class CfirMAG(TrainerDL):
    """
    Configuration for MAG trainer.

    Inherits from TrainerDL.

    Attributes:
        max_epochs (int): Maximum number of training epochs. Default is 10.
        learning_rate (float): Learning rate for the optimizer. Default is 0.001.
        early_stopping_patience (int): Number of epochs to wait for improvement before early stopping. Default is 5.
        warmup_proportion (float): Proportion of training steps for learning rate warmup. Default is 0.06.
    """

    max_epochs: int = 10
    learning_rate: float = 0.001
    early_stopping_patience: int = 5
    warmup_proportion: float = 0.06


@register_config(group=GROUP)
@dataclass
class PLMASCondPred(TrainerDL):
    """
    Configuration for PLMAS trainer.

    Inherits from TrainerDL.

    Attributes:
        max_epochs (int): Maximum number of training epochs. Default is 60.
        learning_rate (float): Learning rate for the optimizer. Default is 0.00003.
        early_stopping_patience (int): Number of epochs to wait for improvement before early stopping. Default is 20.
        gradient_clip_val (float): Gradient clipping value. Default is 1.0.
    """

    learning_rate: float = 0.00003
    max_epochs: int = 60
    early_stopping_patience: int = 20
    gradient_clip_val: float = 1.0


@register_config(group=GROUP)
@dataclass
class CondPredBase(TrainerDL):
    num_workers: int = 4
    max_epochs: int = 40
    learning_rate: float = 0.00001
    warmup_proportion: float = 0.06
    early_stopping_patience: int = 8
    do_fancy_sampling: bool = False
    wandb_project: str = "task-decoding"


@register_config(group=GROUP)
@dataclass
class DecodingReadingGoalsACLTrainerArgs(CondPredBase):
    wandb_project: str = "decoding-reading-goals-ACL"
    early_stopping_patience: int = 4


@register_config(group=GROUP)
@dataclass
class CondPredSpecial(TrainerDL):
    num_workers: int = 8
    max_epochs: int = 200
    learning_rate: float = 0.00007
    warmup_proportion: float = 0.06
    early_stopping_patience: int = 60
    do_fancy_sampling: bool = False
    wandb_project: str = "task-decoding-rebattle"


@register_config(group=GROUP)
@dataclass
class QPredTrainer(TrainerDL):
    num_workers: int = 8
    max_epochs: int = 40
    learning_rate: float = 0.001
    warmup_proportion: float = 0.06
    early_stopping_patience: int = 10
    do_fancy_sampling: bool = False
    wandb_project: str = "question-prediction"


@register_config(group=GROUP)
@dataclass
class QuestionDecodingTrainerArgs(QPredTrainer):
    wandb_project: str = "question-decoding"
    early_stopping_patience: int = 4

    # supported models: LlavaOneStopModel
    use_multistage_training_callback: bool = False


@register_config(group=GROUP)
@dataclass
class QuestionDecodingForLossTrainerArgs(QuestionDecodingTrainerArgs):
    optimize_for_loss: bool = True
    early_stopping_patience: int = 62
    use_multistage_training_callback: bool = True


@register_config(group=GROUP)
@dataclass
class QuestionDecodingTrainerDEBUGArgs(QPredTrainer):
    wandb_project: str = "question-decoding-debug"
    early_stopping_patience: int = 4


@register_config(group=GROUP)
@dataclass
class QuestionDecodingAugTrainerArgs(
    QPredTrainer
):  # inherits from QPredTrainer becuase old RoBERTa sweeps of QP are based on this trainer
    do_fancy_sampling: bool = False  # changed 25-02-2025


@register_config(group=GROUP)
@dataclass
class QPredSubTask1Trainer(TrainerDL):
    num_workers: int = 8
    max_epochs: int = 40
    learning_rate: float = 0.0002
    warmup_proportion: float = 0.06
    early_stopping_patience: int = 10
    do_fancy_sampling: bool = False
    wandb_project: str = "question-prediction-sub-task-1"


@register_config(group=GROUP)
@dataclass
class QPredSubTask2Trainer(TrainerDL):
    num_workers: int = 8
    max_epochs: int = 40
    learning_rate: float = 0.001
    warmup_proportion: float = 0.06
    early_stopping_patience: int = 10
    do_fancy_sampling: bool = False
    wandb_project: str = "question-prediction-sub-task-2"


@register_config(group=GROUP)
@dataclass
class LlavaOneStopQPredTrainer(QuestionDecodingTrainerArgs):
    learning_rate: float = 0.00001
    early_stopping_patience: int = 8


# Use the TrainerML class from trainer_args.py instead of duplicating code
@register_config(group=GROUP)
@dataclass
class CfirMLQCond(TrainerML):
    """
    Trainer arguments for the Cfir model.

    Attributes:
        wandb_project (str): Project name for Weights & Biases logging.
    """

    wandb_project: str = "question_decoding+gathering"


@register_config(group=GROUP)
@dataclass
class CfirMLQPred(TrainerML):
    """
    Trainer arguments for the Cfir model.

    Attributes:
        wandb_project (str): Project name for Weights & Biases logging.
    """

    wandb_project: str = "question_decoding"


@register_config(group=GROUP)
@dataclass
class CfirJunk(TrainerML):
    """
    Trainer arguments for the Cfir model.

    Attributes:
        wandb_project (str): Project name for Weights & Biases logging.
    """

    wandb_project: str = "junk"


@register_config(group=GROUP)
@dataclass
class CfirMLVanila(TrainerML):
    """
    Trainer arguments for the Cfir model.

    Attributes:
        wandb_project (str): Project name for Weights & Biases logging.
    """

    wandb_project: str = "default"


@register_config(group=GROUP)
@dataclass
class RereadMLVanila(TrainerML):
    """
    Trainer arguments for reread decoding ml baselines.

    Attributes:
        num_workers (int): Number of workers for data loading.
        wandb_project (str): Project name for Weights & Biases logging.
    """

    num_workers: int = 0
    wandb_project: str = "reread-decoding"


@register_config(group=GROUP)
@dataclass
class IsLonelyQuestionPred(TrainerML):
    """
    Trainer arguments for the IsLonelyQuestionPred model.

    Attributes:
        wandb_project (str): Project name for Weights & Biases logging.
    """

    wandb_project: str = "is-lonely-question-prediction"


@register_config(group=GROUP)
@dataclass
class QuestionPredictionTrainerArgs(TrainerDL):
    num_workers: int = 8
    max_epochs: int = 40
    learning_rate: float = 1
    warmup_proportion: float = 0.06
    early_stopping_patience: int = 10
    do_fancy_sampling: bool = False
    wandb_project: str = "question-prediction-feature-ablation"
    log_gradients: bool = True
    gradient_clip_val: float = 2.0


@register_config(group=GROUP)
@dataclass
class QuestionGenerationTrainerArgs(QuestionPredictionTrainerArgs):
    optimize_for_loss: bool = True
    use_multistage_training_callback: bool = False
    wandb_project: str = "q-pred-llava-opt-for-loss-true-q-only"
    precision: Precision = Precision.BF16_MIXED
    max_epochs: int = 7  # based on 2 folds
    early_stopping_patience: int = 7
    learning_rate: float = 0.00003
