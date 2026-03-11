from dataclasses import dataclass, field

from src.configs.constants import (
    BackboneNames,
    ConfigName,
    DataRepresentation,
    ModelNames,
)
from src.configs.model_args.base_model_args import BaseModelParams, DLModelArgs
from src.configs.tasks import (
    ConditionPredCfg,
    PredCfg,
    QPredCfg,
    QPredSubTask1Cfg,
    QPredSubTask2Cfg,
)
from src.configs.utils import register_config

GROUP = ConfigName.MODEL


@dataclass
class PLMASfParams(BaseModelParams):
    """
    Configuration for the PLMASf model.

    Attributes
    ----------
    model_name : ModelNames
        The name of the model.
    lstm_hidden_size : int
        Hidden size for the LSTM layers.
    lstm_num_layers : int
        Number of LSTM layers in the model.
    lstm_dropout : float
        Dropout rate for the LSTM layers.
    """

    model_name: ModelNames = ModelNames.PLMASF_MODEL

    lstm_hidden_size: int = 70

    # fixation sequence encoder - lstm
    lstm_num_layers: int = 1
    lstm_dropout: float = 0.1


@register_config(group=GROUP)
@dataclass
class PLMASfArgs(DLModelArgs):
    """
    Arguments for the PLMASf model.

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
    add_question : bool
        Whether to add question information.
    model_params : PLMASfParams
        Parameters for the PLMASf model.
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

    add_question: bool = False

    # model parameters
    model_params: PLMASfParams = field(
        default_factory=lambda: PLMASfParams(
            model_name=ModelNames.PLMASF_MODEL,
            class_weights=None,  # Gets overritten by the trainer
        )
    )

    fixation_features: list[str] = field(
        default_factory=lambda: [  #! Keep the order
            "CURRENT_FIX_INTEREST_AREA_INDEX",
            "CURRENT_FIX_DURATION",
            "CURRENT_FIX_NEAREST_INTEREST_AREA_DISTANCE",
            "CURRENT_FIX_Y",
            "NEXT_SAC_DURATION",
            "NEXT_SAC_END_X",
            "NEXT_SAC_START_X",
            "NEXT_SAC_END_Y",
            "NEXT_SAC_START_Y",
        ]
    )
    eye_features: list[str] = field(
        default_factory=lambda: [  #! Keep the order
            "IA_DWELL_TIME",
            "IA_FIRST_RUN_LANDING_POSITION",
            "IA_LAST_RUN_LANDING_POSITION",
            "IA_FIRST_FIXATION_DURATION",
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

    def __post_init__(self):
        super().__post_init__()


@register_config(group=GROUP)
@dataclass
class HallerRNNQPredArgs(PLMASfArgs):
    """
    Haller RNN model
    Question Prediction
    Duplicate data representation

    Attributes
    ----------
    model_params : PLMASfParams
        Parameters for the PLMASf model.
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
    add_question : bool
        Whether to add question information.
    """

    # model parameters
    model_params: PLMASfParams = field(
        default_factory=lambda: PLMASfParams(
            concat_or_duplicate=DataRepresentation.DUPLICATE,
            model_name=ModelNames.PLMASF_MODEL,
            class_weights=None,  # Gets overritten by the trainer
        )
    )
    prediction_config: PredCfg = field(default_factory=QPredCfg)
    batch_size: int = 16
    accumulate_grad_batches: int = 1
    max_seq_len: int = 303  # TODO: check if this can be reduced
    max_eye_len: int = 300  # TODO: check if this can be reduced

    add_question: bool = True


@register_config(group=GROUP)
@dataclass
class HallerRNNQPredSubTask1Args(PLMASfArgs):
    """
    Haller RNN model
    Duplicate data representation

    Attributes
    ----------
    model_params : PLMASfParams
        Parameters for the PLMASf model.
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
    add_question : bool
        Whether to add question information.
    freeze : bool
        Whether to freeze the model parameters.
    """

    # model parameters
    model_params: PLMASfParams = field(
        default_factory=lambda: PLMASfParams(
            concat_or_duplicate=DataRepresentation.DUPLICATE,
            model_name=ModelNames.PLMASF_MODEL,
            class_weights=None,  # Gets overritten by the trainer
        )
    )
    prediction_config: PredCfg = field(default_factory=QPredSubTask1Cfg)
    batch_size: int = 16
    accumulate_grad_batches: int = 1
    max_seq_len: int = 303  # TODO: check if this can be reduced
    max_eye_len: int = 300  # TODO: check if this can be reduced

    add_question: bool = True

    freeze: bool = True


@register_config(group=GROUP)
@dataclass
class HallerRNNQPredSubTask2Args(PLMASfArgs):
    """
    Haller RNN model
    Duplicate data representation

    Attributes
    ----------
    model_params : PLMASfParams
        Parameters for the PLMASf model.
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
    add_question : bool
        Whether to add question information.
    """

    # model parameters
    model_params: PLMASfParams = field(
        default_factory=lambda: PLMASfParams(
            concat_or_duplicate=DataRepresentation.DUPLICATE,
            model_name=ModelNames.PLMASF_MODEL,
            class_weights=None,  # Gets overritten by the trainer
        )
    )
    prediction_config: PredCfg = field(default_factory=QPredSubTask2Cfg)
    batch_size: int = 16
    accumulate_grad_batches: int = 1
    max_seq_len: int = 303  # TODO: check if this can be reduced
    max_eye_len: int = 300  # TODO: check if this can be reduced

    add_question: bool = True
