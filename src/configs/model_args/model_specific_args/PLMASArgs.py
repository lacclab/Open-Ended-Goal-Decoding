from dataclasses import dataclass, field

from src.configs.constants import BackboneNames, ConfigName, ModelNames
from src.configs.model_args.base_model_args import BaseModelParams, DLModelArgs
from src.configs.tasks import ConditionPredCfg, PredCfg
from src.configs.utils import register_config

GROUP = ConfigName.MODEL


@dataclass
class PLMASParams(BaseModelParams):
    """
    Configuration for the PLMAS model.

    Attributes
    ----------
    model_name : ModelNames
        The name of the model.
    lstm_num_layers : int
        Number of LSTM layers in the model.
    lstm_dropout : float
        Dropout rate for the LSTM layers.
    """

    model_name: ModelNames = ModelNames.PLMAS_MODEL

    # fixation sequence encoder - lstm
    lstm_num_layers: int = 2
    lstm_dropout: float = 0.1


@register_config(group=GROUP)
@dataclass
class PLMASArgs(DLModelArgs):
    """
    Arguments for the PLMAS model.

    Attributes
    ----------
    batch_size : int
        The batch size for training.
    accumulate_grad_batches : int
        The number of batches to accumulate gradients before updating the weights.
    backbone : BackboneNames
        The backbone model to use.
    prediction_config : PredCfg
        Configuration for prediction.
    use_fixation_report : bool
        Whether to use fixation report.
    text_dim : int
        Dimension of the text input.
    max_seq_len : int
        Maximum sequence length of the text input.
    max_eye_len : int
        Maximum sequence length of the eye data.
    add_contrastive_loss : bool
        Whether to add contrastive loss.
    freeze : bool
        Whether to freeze the model parameters.
    model_params : PLMASParams
        Parameters for the PLMAS model.
    fixation_features : list[str]
        List of fixation features to use.
    eye_features : list[str]
        List of eye features to use.
    ia_categorical_features : list[str]
        List of categorical interest area features.
    """

    batch_size: int = 128
    accumulate_grad_batches: int = 2
    backbone: BackboneNames = BackboneNames.ROBERTA_LARGE
    prediction_config: PredCfg = field(default_factory=ConditionPredCfg)
    use_fixation_report: bool = True
    text_dim: int = 768 if backbone == BackboneNames.ROBERTA_BASE else 1024
    max_seq_len: int = 311
    max_eye_len: int = 300
    add_contrastive_loss: bool = False
    freeze: bool = True

    # model parameters
    model_params: PLMASParams = field(
        default_factory=lambda: PLMASParams(
            model_name=ModelNames.PLMAS_MODEL,
            class_weights=None,  # Gets overritten by the trainer if not None
        )
    )

    fixation_features: list[str] = field(
        default_factory=lambda: [  #! Keep the order of the first 3 here - the model assumes their existance in this order
            "CURRENT_FIX_INTEREST_AREA_INDEX",
            "CURRENT_FIX_DURATION",
            "CURRENT_FIX_NEAREST_INTEREST_AREA_DISTANCE",
        ]
    )
    eye_features: list[str] = field(
        default_factory=lambda: [
            "IA_DWELL_TIME",
        ]
    )

    ia_categorical_features: list[str] = field(  # They are exluded
        default_factory=lambda: [
            "is_content_word",
            "ptb_pos",
            "Entity",
            "POS",
            "Head_Direction",
            "TRIAL_IA_COUNT",
            "TRIAL_IA_COUNT",
            "IA_REGRESSION_OUT_FULL_COUNT",
            "IA_FIXATION_COUNT",
            "IA_REGRESSION_IN_COUNT",
        ]
    )


@register_config(group=GROUP)
@dataclass
class PLMASCondPredArgs(PLMASArgs):
    """
    Arguments for the PLMAS model with condition prediction.

    Attributes
    ----------
    prediction_config : PredCfg
        Configuration for prediction.
    batch_size : int
        The batch size for training.
    accumulate_grad_batches : int
        The number of batches to accumulate gradients before updating the weights.
    max_seq_len : int
        Maximum sequence length of the text input.
    max_eye_len : int
        Maximum sequence length of the eye data.
    """

    prediction_config: PredCfg = field(default_factory=ConditionPredCfg)
    batch_size: int = 16
    accumulate_grad_batches: int = 1
    max_seq_len: int = 228  # in use only for creating TextDataset
    max_eye_len: int = 258
