from dataclasses import dataclass, field

from src.configs.constants import (
    BackboneNames,
    ConfigName,
    DataRepresentation,
    ModelNames,
)
from src.configs.model_args.base_model_args import BaseModelParams, DLModelArgs
from src.configs.tasks import (
    PredCfg,
    QPredCfg,
    QPredSubTask1Cfg,
    QPredSubTask2Cfg,
)
from src.configs.utils import register_config

GROUP = ConfigName.MODEL


@dataclass
class LlavaOneStopParams(BaseModelParams):
    """
    Configuration class for LlavaOneStop model parameters.

    Attributes:
        model_name (ModelNames): The name of the model. Default is ModelNames.LLAVAA_ONESTOP_MODEL.
        fixations_hidden_size (int): The hidden size of the fixation data. Default is 256.
        fixations_tower_dropout (float): The dropout rate for the fixation tower. Default is 0.1.
        prepend_eye_data (bool): Whether to prepend eye data. Default is False.
        concat_or_duplicate (DataRepresentation): The data representation mode. Default is DataRepresentation.CONCAT.
        llava_config_path (str): The path to the Llava configuration. Default is "llava-hf/llava-onevision-qwen2-0.5b-si-hf".
    """

    model_name: ModelNames = ModelNames.LLAVAA_ONESTOP_MODEL
    fixations_hidden_size: int = 256
    fixations_tower_dropout: float = 0.1
    prepend_eye_data: bool = False
    concat_or_duplicate: DataRepresentation = DataRepresentation.CONCAT
    llava_config_path: str = "llava-hf/llava-onevision-qwen2-0.5b-si-hf"


@dataclass
class LlavaOneStopArgs(DLModelArgs):
    """
    Configuration class for LlavaOneStop model arguments.

    Attributes:
        backbone (BackboneNames): The name of the backbone model. Default is BackboneNames.ROBERTA_BASE.
        model_params (LlavaOneStopParams): The model parameters. Default is an instance of LlavaOneStopParams.
        batch_size (int): The batch size. Default is 1.
        accumulate_grad_batches (int): The number of batches to accumulate gradients. Default is 16 // batch_size.
        use_fixation_report (bool): Whether to use the fixation report. Default is True.
    """

    backbone: BackboneNames = BackboneNames.ROBERTA_BASE
    model_params: LlavaOneStopParams = field(
        default_factory=lambda: LlavaOneStopParams(
            concat_or_duplicate=DataRepresentation.CONCAT,
            class_weights=None,
        )
    )

    batch_size: int = 1
    accumulate_grad_batches: int = 16 // batch_size

    use_fixation_report: bool = True

    optimize_for_true_question_only: bool = False

    freeze_lm: bool = True

    use_torch_compile: bool = False
    """Whether to compile the model with torch.compile() for 20-30% speedup"""

    predict_generateion: bool = False

    text_only: bool = (
        False  # if True, only use text input (no eye data) for question prediction
    )


@register_config(GROUP)
@dataclass
class LlavaOneStopQPredArgs(LlavaOneStopArgs):
    """
    Configuration class for LlavaOneStop model arguments for question prediction.
    The model will be trained on CELoss of generating the right question,
    and be tested by predicting the question with the lowest perplexity.

    Attributes:
        prediction_config (PredCfg): The prediction configuration. Default is an instance of QPredCfg.
        model_params (LlavaOneStopParams): The model parameters. Default is an instance of LlavaOneStopParams.
        max_seq_len (int): The maximum sequence length. Default is 400.
        max_eye_len (int): The maximum eye sequence length. Default is 300.
    """

    prediction_config: PredCfg = field(default_factory=lambda: QPredCfg())
    model_params: LlavaOneStopParams = field(
        default_factory=lambda: LlavaOneStopParams(
            concat_or_duplicate=DataRepresentation.DUPLICATE,
            class_weights=None,
            fixations_hidden_size=1024,
        )
    )

    max_seq_len: int = 400  # TODO: check if this can be reduced
    max_eye_len: int = 300  # TODO: check if this can be reduced


@register_config(GROUP)
@dataclass
class LlavaOneStopQPredLoRAArgs(LlavaOneStopQPredArgs):
    use_lora: bool = True


@register_config(GROUP)
@dataclass
class LlavaOneStopQPredOptTrueQOnlyArgs(LlavaOneStopQPredLoRAArgs):
    optimize_for_true_question_only: bool = True
    max_seq_len: int = 303
    max_eye_len: int = 300
    use_torch_compile: bool = False
    freeze_lm: bool = True  # Keep frozen for LoRA training
    predict_generateion: bool = True  # use only in predict_step


@register_config(GROUP)
@dataclass
class LlavaOneStopQPredOptTrueQOnlyTextArgs(LlavaOneStopQPredOptTrueQOnlyArgs):
    text_only: bool = True


@register_config(GROUP)
@dataclass
class LlavaOneStopQGenerationLoRAArgs(LlavaOneStopQPredLoRAArgs):
    model_params: LlavaOneStopParams = field(
        default_factory=lambda: LlavaOneStopParams(
            concat_or_duplicate=DataRepresentation.DUPLICATE,
            class_weights=None,
            fixations_hidden_size=768,
        )
    )


@register_config(GROUP)
@dataclass
class LlavaOneStopQPredSubTask1Args(LlavaOneStopArgs):
    """
    Configuration class for LlavaOneStop model arguments for question prediction.
    The model will be trained on CELoss of generating the right question,
    and be tested by predicting the question with the lowest perplexity.

    Attributes:
        prediction_config (PredCfg): The prediction configuration. Default is an instance of QPredSubTask1Cfg.
        model_params (LlavaOneStopParams): The model parameters. Default is an instance of LlavaOneStopParams.
        max_seq_len (int): The maximum sequence length. Default is 400.
        max_eye_len (int): The maximum eye sequence length. Default is 300.
    """

    prediction_config: PredCfg = field(default_factory=lambda: QPredSubTask1Cfg())
    model_params: LlavaOneStopParams = field(
        default_factory=lambda: LlavaOneStopParams(
            concat_or_duplicate=DataRepresentation.DUPLICATE,
            class_weights=None,
        )
    )

    max_seq_len: int = 400  # TODO: check if this can be reduced
    max_eye_len: int = 300  # TODO: check if this can be reduced


@register_config(GROUP)
@dataclass
class LlavaOneStopQPredSubTask2Args(LlavaOneStopArgs):
    """
    Configuration class for LlavaOneStop model arguments for question prediction.
    The model will be trained on CELoss of generating the right question,
    and be tested by predicting the question with the lowest perplexity.

    Attributes:
        prediction_config (PredCfg): The prediction configuration. Default is an instance of QPredSubTask2Cfg.
        model_params (LlavaOneStopParams): The model parameters. Default is an instance of LlavaOneStopParams.
        max_seq_len (int): The maximum sequence length. Default is 400.
        max_eye_len (int): The maximum eye sequence length. Default is 300.
    """

    prediction_config: PredCfg = field(default_factory=lambda: QPredSubTask2Cfg())
    model_params: LlavaOneStopParams = field(
        default_factory=lambda: LlavaOneStopParams(
            concat_or_duplicate=DataRepresentation.DUPLICATE,
            class_weights=None,
        )
    )

    max_seq_len: int = 400  # TODO: check if this can be reduced
    max_eye_len: int = 300  # TODO: check if this can be reduced


@register_config(GROUP)
@dataclass
class LlavaOneStopQPredConcatArgs(LlavaOneStopArgs):
    """
    Configuration class for LlavaOneStop model arguments for question prediction.
    The model will be trained on CELoss of generating the right question,
    and be tested by predicting the question with the lowest perplexity.

    Attributes:
        prediction_config (PredCfg): The prediction configuration. Default is an instance of QPredCfg.
        model_params (LlavaOneStopParams): The model parameters. Default is an instance of LlavaOneStopParams.
        max_seq_len (int): The maximum sequence length. Default is 400.
        max_eye_len (int): The maximum eye sequence length. Default is 300.
    """

    prediction_config: PredCfg = field(default_factory=lambda: QPredCfg())
    model_params: LlavaOneStopParams = field(
        default_factory=lambda: LlavaOneStopParams(
            concat_or_duplicate=DataRepresentation.CONCAT,
            class_weights=None,
        )
    )

    max_seq_len: int = 400  # TODO: check if this can be reduced
    max_eye_len: int = 300  # TODO: check if this can be reduced


@register_config(GROUP)
@dataclass
class LlavaOneStopQPredSubTask1ConcatArgs(LlavaOneStopArgs):
    """
    Configuration class for LlavaOneStop model arguments for question prediction.
    The model will be trained on CELoss of generating the right question,
    and be tested by predicting the question with the lowest perplexity.

    Attributes:
        prediction_config (PredCfg): The prediction configuration. Default is an instance of QPredSubTask1Cfg.
        model_params (LlavaOneStopParams): The model parameters. Default is an instance of LlavaOneStopParams.
        max_seq_len (int): The maximum sequence length. Default is 400.
        max_eye_len (int): The maximum eye sequence length. Default is 300.
    """

    prediction_config: PredCfg = field(default_factory=lambda: QPredSubTask1Cfg())
    model_params: LlavaOneStopParams = field(
        default_factory=lambda: LlavaOneStopParams(
            concat_or_duplicate=DataRepresentation.CONCAT,
            class_weights=None,
        )
    )

    max_seq_len: int = 400  # TODO: check if this can be reduced
    max_eye_len: int = 300  # TODO: check if this can be reduced
