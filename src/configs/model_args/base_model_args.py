"""
This module contains dataclasses for defining model arguments and parameters.

The module defines a hierarchy of configuration classes:
- Common base configuration classes for all models (BaseModelParams, CommonBaseModelArgs)
- Specialized configuration classes for deep learning models (BaseModelArgs)
- Specialized configuration classes for machine learning models (MLModelArgs)
"""

from dataclasses import dataclass, field
from typing import Any

from omegaconf import MISSING

from src.configs.constants import (
    BackboneNames,
    DataRepresentation,
    FeatureMode,
    ItemLevelFeaturesModes,
    MLModelNames,
    ModelNames,
)
from src.configs.tasks import (
    PredCfg,
)


@dataclass
class BaseModelParams:
    """
    Base configuration class for common model parameters.

    Attributes:
        model_name: The name of the model. Must be specified.
        class_weights: Weights for each class in the loss function.
            None means equal weight for all classes. Default is None.
        concat_or_duplicate: The mode for handling the multiple choice selections.
            This can be either 'concat' to concatenate the data (e.g. {P||Q||A1||A2||A3||A4}),
            or 'duplicate' to duplicate the data (e.g. {P||Q||A1, P||Q||A2, P||Q||A3, P||Q||A4}).
        prepend_eye_data: A flag indicating whether to prepend the eye data to the input.
            If True, the eye data will be added at the beginning of the input. Default is False.
        item_level_features_modes: Modes for item-level features.
    """

    model_name: ModelNames | MLModelNames = MISSING
    class_weights: list[float] | None = None
    concat_or_duplicate: DataRepresentation = DataRepresentation.CONCAT
    prepend_eye_data: bool = False
    item_level_features_modes: list[ItemLevelFeaturesModes] = field(
        default_factory=list
    )


@dataclass
class BaseMLModelParams(BaseModelParams):
    """
    Base configuration for machine learning models.

    Attributes
    ----------
    model_name : MLModelNames
        The name of the machine learning model.
    sklearn_pipeline : Any
        The scikit-learn pipeline for the model.
    sklearn_pipeline_params : dict
        Parameters for the scikit-learn pipeline.
    use_DWELL_TIME_WEIGHTED_PARAGRAPH_DOT_QUESTION_CLS_NO_CONTEXT : bool
        Whether to use dwell time weighted paragraph dot question CLS without context.
    use_QUESTION_RELEVANCE_SPAN_DOT_IA_DWELL_NO_CONTEXT : bool
        Whether to use question relevance span dot IA dwell without context.
    """

    model_name: MLModelNames = MISSING
    sklearn_pipeline: Any = MISSING
    sklearn_pipeline_params: dict = field(default_factory=dict)

    # Additional features for ML models
    use_DWELL_TIME_WEIGHTED_PARAGRAPH_DOT_QUESTION_CLS_NO_CONTEXT: bool = False
    use_QUESTION_RELEVANCE_SPAN_DOT_IA_DWELL_NO_CONTEXT: bool = False

    def init_sklearn_pipeline_params(self):
        """
        Initialize scikit-learn pipeline parameters.

        This method iterates over the attributes of the class and adds them to the pipeline parameters.
        """
        # create sklearn pipeline params
        # pass over the attributes of the class and add them to the pipeline params
        for key, value in self.__dict__.items():
            if key.startswith("sklearn_pipeline_param_"):
                self.sklearn_pipeline_params[
                    key.replace("sklearn_pipeline_param_", "")
                ] = value


@dataclass
class BaseModelArgs:
    """
    Common base configuration class for model arguments shared by all models.

    This class contains the shared parameters between deep learning and machine learning models.
    """

    batch_size: int = MISSING
    prediction_config: PredCfg = MISSING
    text_dim: int = -1
    max_seq_len: int = MISSING  # longest text input sequence in the dataset in tokens
    max_eye_len: int = MISSING  # longest eye sequence in the dataset in tokens
    use_fixation_report: bool = MISSING

    eyes_dim: int | None = None  # Defined according to ia_features
    fixation_dim: int | None = (
        None  # Defined according to fixation_features + ia_features
    )

    feature_mode: FeatureMode = FeatureMode.EYES_WORDS
    word_features: list[str] = field(
        default_factory=lambda: [
            "gpt2_surprisal",
            "wordfreq_frequency",
            "word_length",
            "start_of_line",
            "end_of_line",
            "is_content_word",
            "ptb_pos",
            "left_dependents_count",
            "right_dependents_count",
            "distance_to_head",
        ]
    )
    eye_features: list[str] = field(
        default_factory=lambda: [
            "IA_DWELL_TIME",
            "IA_DWELL_TIME_%",
            "IA_FIXATION_%",
            "IA_FIXATION_COUNT",
            "IA_REGRESSION_IN_COUNT",
            "IA_REGRESSION_OUT_FULL_COUNT",
            "IA_RUN_COUNT",
            "IA_FIRST_FIXATION_DURATION",
            "IA_FIRST_FIXATION_VISITED_IA_COUNT",
            "IA_FIRST_RUN_DWELL_TIME",
            "IA_FIRST_RUN_FIXATION_COUNT",
            "IA_SKIP",
            "IA_REGRESSION_PATH_DURATION",
            "IA_REGRESSION_OUT_COUNT",
            "IA_SELECTIVE_REGRESSION_PATH_DURATION",
            "IA_LAST_FIXATION_DURATION",
            "IA_LAST_RUN_DWELL_TIME",
            "IA_LAST_RUN_FIXATION_COUNT",
            "IA_TOP",
            "IA_LEFT",
            "IA_FIRST_FIX_PROGRESSIVE",
            "normalized_ID",
            "PARAGRAPH_RT",
            "total_skip",
        ]
    )

    ia_features: list[str] = MISSING

    fixation_features: list[str] = field(
        default_factory=lambda: [
            "CURRENT_FIX_INDEX",
            "CURRENT_FIX_DURATION",
            "CURRENT_FIX_PUPIL",
            "CURRENT_FIX_X",
            "CURRENT_FIX_Y",
            "NEXT_FIX_ANGLE",
            "NEXT_FIX_INTEREST_AREA_INDEX",
            "PREVIOUS_FIX_ANGLE",
            "NEXT_FIX_DISTANCE",
            "PREVIOUS_FIX_DISTANCE",
            "NEXT_SAC_AMPLITUDE",
            "NEXT_SAC_ANGLE",
            "NEXT_SAC_AVG_VELOCITY",
            "NEXT_SAC_DURATION",
            "NEXT_SAC_PEAK_VELOCITY",
            # "NEXT_SAC_BLINK_DURATION", # Mostly NaNs
        ]
    )

    ia_categorical_features: list[str] = field(
        default_factory=lambda: [
            "ptb_pos",
            # "IA_ID",
            # "IA_LABEL",
        ]
    )

    compute_trial_level_features: bool = False
    n_tokens: int = 0
    eye_token_id: int = 0
    sep_token_id: int = 0
    is_training: bool = False

    experiment_var_fixations_to_use_percentage: float = 1.0

    def __post_init__(self):
        """
        Post-initialization hook to compute `eyes_dim` and `fixation_dim` based on the feature lists.
        """
        if self.feature_mode == FeatureMode.EYES_WORDS:
            self.ia_features = self.eye_features + self.word_features
        elif self.feature_mode == FeatureMode.EYES:
            self.ia_features = self.eye_features
        elif self.feature_mode == FeatureMode.WORDS:
            self.ia_features = self.word_features

        n_categorical_features = len(self.ia_categorical_features)
        self.eyes_dim = len(self.ia_features) - n_categorical_features
        self.fixation_dim = len(self.fixation_features) + self.eyes_dim

        self.ia_features_to_add_to_fixation_data = self.ia_features


@dataclass
class DLModelArgs(BaseModelArgs):
    """
    Base configuration class for deep learning model arguments.

    Attributes:
        model_params (BaseModelParams): The model parameters. Must be specified.
        backbone (BackboneNames): The backbone model to use. Must be specified.
        accumulate_grad_batches (int): The number of batches to accumulate gradients before updating the weights.
        contrastive_loss_embd_dim (int): Embedding dimension for contrastive loss.
        hf_access_token (str | None): HuggingFace access token for private models.
        preorder (bool): Order the answers and convert labels according to ABCD order before model input.
    """

    model_params: BaseModelParams = MISSING
    backbone: BackboneNames = MISSING
    contrastive_loss_embd_dim: int = -1
    hf_access_token: str | None = None
    accumulate_grad_batches: int = 1
    preorder: bool = True

    def __post_init__(self):
        """
        Post-initialization hook to compute dimensions and set derived parameters.
        """
        super().__post_init__()

        self.text_dim = self.get_text_dim(self.backbone)

        # if contrastive_loss_embd_dim is still missing, set it to the text_dim
        if self.contrastive_loss_embd_dim == -1:
            self.contrastive_loss_embd_dim = self.text_dim

    @staticmethod
    def get_text_dim(backbone: BackboneNames | str) -> int:
        if backbone in (BackboneNames.ROBERTA_BASE,):
            print(f"Backbone {backbone} is recognized, setting text_dim to 768")
            return 768
        elif backbone in (BackboneNames.LLAVA_ONEVISION_QWEN2_0_5B_SI):
            print(f"Backbone {backbone} is recognized, setting text_dim to 896")
            return 896
        elif backbone in (BackboneNames.ROBERTA_LARGE):
            print(f"Backbone {backbone} is recognized, setting text_dim to 1024")
            return 1024
        else:
            print(f"Backbone {backbone} not recognized, setting text_dim to 0")
            return 0


@dataclass
class MLModelArgs(BaseModelArgs):
    """
    Base configuration class for machine learning model arguments.

    Attributes:
        model_params (BaseMLModelParams): The machine learning model parameters.
        preorder (bool): Whether to preorder the data.
    """

    model_params: BaseMLModelParams = MISSING
    preorder: bool = False
