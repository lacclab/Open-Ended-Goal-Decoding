from dataclasses import dataclass, field

from src.configs.constants import (
    ConfigName,
    ItemLevelFeaturesModes,
    MLModelNames,
)
from src.configs.model_args.base_model_args import BaseMLModelParams, MLModelArgs
from src.configs.tasks import (
    ConditionPredCfg,
    IsCorrectPredCfg,
    PredCfg,
    QPredCfg,
)
from src.configs.utils import register_config

GROUP = ConfigName.MODEL


@dataclass
class DummyClassifierMLParams(BaseMLModelParams):
    """
    Configuration for the Dummy Classifier model.

    Attributes
    ----------
    concat_or_duplicate : str
        The mode for handling the multiple-choice data.
        This can be either 'concat' to concatenate the data, or 'duplicate' to duplicate the data.
    item_level_features_modes : list[ItemLevelFeaturesModes]
        List of item-level feature modes to use.
    model_name : MLModelNames
        The name of the machine learning model.
    sklearn_pipeline : tuple
        The scikit-learn pipeline for the model.
    sklearn_pipeline_param_clf__strategy : str
        Strategy to use for the dummy classifier. Options are "stratified", "most_frequent", "prior", "uniform".
    sklearn_pipeline_param_clf__random_state : int
        Random state for the dummy classifier.
    """

    concat_or_duplicate: str = "concat"
    item_level_features_modes: list[ItemLevelFeaturesModes] = field(
        default_factory=lambda: []
    )
    model_name: MLModelNames = MLModelNames.DUMMY_CLASSIFIER
    sklearn_pipeline: tuple = (("clf", "sklearn.dummy.DummyClassifier"),)
    # sklearn pipeline params
    #! note the naming convention for the parameters:
    #! sklearn_pipeline_param_<pipline_element_name>__<param_name>

    # clf params
    sklearn_pipeline_param_clf__strategy: str = (
        "most_frequent"  # "stratified", "most_frequent", "prior", "uniform"
    )
    sklearn_pipeline_param_clf__random_state: int = 1


@register_config(group=GROUP)
@dataclass
class DummyClassifierMLArgs(MLModelArgs):
    """
    Model arguments for the Dummy Classifier model.

    Attributes
    ----------
    batch_size : int
        The batch size for training.
    model_params : BaseMLModelParams
        The model parameters.
    prediction_config : PredCfg
        The prediction configuration.
    text_dim : int
        The dimension of the text input.
    max_seq_len : int
        The maximum sequence length of the text input in tokens.
    max_eye_len : int
        The maximum sequence length of the eye data in tokens.
    use_fixation_report : bool
        Whether to use the fixation report.
    backbone : str
        The backbone model to use.
    """

    batch_size: int = -1
    model_params: BaseMLModelParams = field(
        default_factory=lambda: DummyClassifierMLParams(
            item_level_features_modes=[ItemLevelFeaturesModes.TOTAL_READING_TIME],
        )
    )
    prediction_config: PredCfg = field(default_factory=ConditionPredCfg)
    text_dim: int = 768  # ?
    max_seq_len: int = 228  # in use only for creating TextDataset
    max_eye_len: int = 258
    use_fixation_report: bool = True
    backbone: str = "roberta-base"


@register_config(group=GROUP)
@dataclass
class DummyClassifierCondPredMLArgs(DummyClassifierMLArgs):
    """
    Model arguments for the Dummy Classifier model with condition prediction.

    Inherits from DummyClassifierMLArgs.

    Attributes
    ----------
    prediction_config : PredCfg
        The prediction configuration.
    """

    prediction_config: PredCfg = field(default_factory=ConditionPredCfg)


@register_config(group=GROUP)
@dataclass
class DummyClassifierIsCorrectPredMLArgs(DummyClassifierMLArgs):
    """
    Model arguments for the Dummy Classifier model with correctness prediction.

    Inherits from DummyClassifierMLArgs.

    Attributes
    ----------
    prediction_config : PredCfg
        The prediction configuration.
    max_seq_len : int
        The maximum sequence length of the text input in tokens.
    """

    prediction_config: PredCfg = field(default_factory=IsCorrectPredCfg)
    max_seq_len: int = 311


@register_config(group=GROUP)
@dataclass
class DummyClassifierQPredMLArgs(DummyClassifierMLArgs):
    """
    Model arguments for the Dummy Classifier model with question prediction.

    Inherits from DummyClassifierMLArgs.

    Attributes
    ----------
    prediction_config : PredCfg
        The prediction configuration.
    model_params : BaseMLModelParams
        The model parameters.
    use_fixation_report : bool
        Whether to use the fixation report.
    compute_trial_level_features : bool
        Whether to compute trial-level features.
    ia_features : list[str]
        The list of interest area features to use.
    fixation_features : list[str]
        The list of fixation features to use.
    ia_categorical_features : list[str]
        The list of categorical interest area features.
    """

    prediction_config: PredCfg = field(default_factory=QPredCfg)
    model_params: BaseMLModelParams = field(
        default_factory=lambda: DummyClassifierMLParams(
            concat_or_duplicate="duplicate",
            use_DWELL_TIME_WEIGHTED_PARAGRAPH_DOT_QUESTION_CLS_NO_CONTEXT=True,
            use_QUESTION_RELEVANCE_SPAN_DOT_IA_DWELL_NO_CONTEXT=True,
            item_level_features_modes=[],
        )
    )
    use_fixation_report: bool = False
    compute_trial_level_features: bool = False

    ia_features: list[str] = field(default_factory=lambda: ["IA_DWELL_TIME"])
    fixation_features: list[str] = field(default_factory=lambda: [])
    ia_categorical_features: list[str] = field(default_factory=lambda: [])
