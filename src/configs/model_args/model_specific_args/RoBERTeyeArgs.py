from dataclasses import dataclass, field

from src.configs.constants import (
    BackboneNames,
    ConfigName,
    DataRepresentation,
    ModelNames,
)
from src.configs.model_args.base_model_args import BaseModelParams, DLModelArgs
from src.configs.tasks import (
    IsCorrectPredCfg,
    PredCfg,
    QPredCfg,
    QPredSubTask1Cfg,
    QPredSubTask2Cfg,
)
from src.configs.utils import register_config

GROUP = ConfigName.MODEL


@dataclass
class RoBERTEyeParams(BaseModelParams):
    """
    Configuration for the RoBERTEye model.

    Attributes
    ----------
    concat_or_duplicate : MagModelModes
        The mode for handling the multiple-choice data.
        This can be either 'concat' to concatenate the data, or 'duplicate' to duplicate the data.
    prepend_eye_data : bool
        A flag indicating whether to prepend the eye data to the input.
        If True, the eye data will be added at the beginning of the input (otherwise no eyes!)
    """

    model_name: ModelNames = ModelNames.ROBERTEYE_MODEL
    concat_or_duplicate: DataRepresentation = DataRepresentation.DUPLICATE
    prepend_eye_data: bool = True


@dataclass
class Roberteye(DLModelArgs):
    model_params: RoBERTEyeParams = field(
        default_factory=lambda: RoBERTEyeParams(
            concat_or_duplicate=DataRepresentation.CONCAT,
            class_weights=None,
        )
    )
    max_seq_len: int = 313
    max_eye_len: int = 313
    prediction_config: PredCfg = field(default_factory=IsCorrectPredCfg)
    batch_size: int = 4
    accumulate_grad_batches: int = 16 // batch_size
    backbone: BackboneNames = BackboneNames.ROBERTA_LARGE
    freeze: bool = True
    add_contrastive_loss: bool = False
    eye_projection_dropout: float = 0.3
    eye_projection_MAGModule: bool = False
    token_type_num: int = 2
    #! Don't change the following
    n_tokens: int = 0
    eye_token_id: int = 0
    sep_token_id: int = 0
    is_training: bool = False


@register_config(group=GROUP)
@dataclass
class RoberteyeFixation(Roberteye):
    """RoBERTeye Model (concat)"""

    use_fixation_report: bool = True
    batch_size: int = 2
    accumulate_grad_batches: int = 16 // batch_size


@register_config(group=GROUP)
@dataclass
class RoberteyeFQPredArgs(RoberteyeFixation):
    prediction_config: PredCfg = field(default_factory=QPredCfg)

    model_params: RoBERTEyeParams = field(
        default_factory=lambda: RoBERTEyeParams(
            concat_or_duplicate=DataRepresentation.DUPLICATE,
            class_weights=None,
        )
    )

    max_seq_len: int = 303  # TODO: check if this can be reduced
    max_eye_len: int = 300  # TODO: check if this can be reduced

    freeze: bool = True


@register_config(group=GROUP)
@dataclass
class RoberteyeFQPredSubTask1Args(RoberteyeFixation):
    prediction_config: PredCfg = field(default_factory=QPredSubTask1Cfg)

    model_params: RoBERTEyeParams = field(
        default_factory=lambda: RoBERTEyeParams(
            concat_or_duplicate=DataRepresentation.DUPLICATE,
            class_weights=None,
        )
    )

    max_seq_len: int = 303  # TODO: check if this can be reduced
    max_eye_len: int = 300  # TODO: check if this can be reduced

    freeze: bool = True


@register_config(group=GROUP)
@dataclass
class RoberteyeFQPredSubTask2Args(RoberteyeFixation):
    prediction_config: PredCfg = field(default_factory=QPredSubTask2Cfg)

    model_params: RoBERTEyeParams = field(
        default_factory=lambda: RoBERTEyeParams(
            concat_or_duplicate=DataRepresentation.DUPLICATE,
            class_weights=None,
        )
    )

    max_seq_len: int = 303  # TODO: check if this can be reduced
    max_eye_len: int = 300  # TODO: check if this can be reduced

    freeze: bool = True


@register_config(group=GROUP)
@dataclass
class RobertaeyeFQPredNoRTArgs(RoberteyeFQPredArgs):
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
            # "PARAGRAPH_RT",  # This feature is another level aggregation (paragraph level),
            # thus including it must come with additional paragraph level aggregation of the FF.
            "total_skip",
        ]
    )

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
        ]
    )

    ia_categorical_features: list[str] = field(
        default_factory=lambda: [
            "ptb_pos",
            # "IA_ID",
            # "IA_LABEL",
        ]
    )


@register_config(group=GROUP)
@dataclass
class RobertaeyeFQPredNoFFArgs(RoberteyeFQPredArgs):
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
            # "PARAGRAPH_RT",  # This feature is another level aggregation (paragraph level),
            # thus including it must come with additional paragraph level aggregation of the FF.
            "total_skip",
        ]
    )

    fixation_features: list[str] = field(default_factory=lambda: [])
    # fixation_features: list[str] = field(
    #     default_factory=lambda: [
    #         "CURRENT_FIX_INDEX",
    #         "CURRENT_FIX_DURATION",
    #         "CURRENT_FIX_PUPIL",
    #         "CURRENT_FIX_X",
    #         "CURRENT_FIX_Y",
    #         "NEXT_FIX_ANGLE",
    #         "NEXT_FIX_INTEREST_AREA_INDEX",
    #         "PREVIOUS_FIX_ANGLE",
    #         "NEXT_FIX_DISTANCE",
    #         "PREVIOUS_FIX_DISTANCE",
    #         "NEXT_SAC_AMPLITUDE",
    #         "NEXT_SAC_ANGLE",
    #         "NEXT_SAC_AVG_VELOCITY",
    #         "NEXT_SAC_DURATION",
    #         "NEXT_SAC_PEAK_VELOCITY",
    #     ]
    # )

    ia_categorical_features: list[str] = field(
        default_factory=lambda: [
            "ptb_pos",
            # "IA_ID",
            # "IA_LABEL",
        ]
    )


@register_config(group=GROUP)
@dataclass
class RobertaeyeFQPredNoWFArgs(RoberteyeFQPredArgs):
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
    eye_features: list[str] = field(default_factory=lambda: [])
    # eye_features: list[str] = field(
    #     default_factory=lambda: [
    #         "IA_DWELL_TIME",
    #         "IA_DWELL_TIME_%",
    #         "IA_FIXATION_%",
    #         "IA_FIXATION_COUNT",
    #         "IA_REGRESSION_IN_COUNT",
    #         "IA_REGRESSION_OUT_FULL_COUNT",
    #         "IA_RUN_COUNT",
    #         "IA_FIRST_FIXATION_DURATION",
    #         "IA_FIRST_FIXATION_VISITED_IA_COUNT",
    #         "IA_FIRST_RUN_DWELL_TIME",
    #         "IA_FIRST_RUN_FIXATION_COUNT",
    #         "IA_SKIP",
    #         "IA_REGRESSION_PATH_DURATION",
    #         "IA_REGRESSION_OUT_COUNT",
    #         "IA_SELECTIVE_REGRESSION_PATH_DURATION",
    #         "IA_LAST_FIXATION_DURATION",
    #         "IA_LAST_RUN_DWELL_TIME",
    #         "IA_LAST_RUN_FIXATION_COUNT",
    #         "IA_TOP",
    #         "IA_LEFT",
    #         "IA_FIRST_FIX_PROGRESSIVE",
    #         "normalized_ID",
    #         # "PARAGRAPH_RT",  # This feature is another level aggregation (paragraph level),
    #         # thus including it must come with additional paragraph level aggregation of the FF.
    #         "total_skip",
    #     ]
    # )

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
        ]
    )

    ia_categorical_features: list[str] = field(
        default_factory=lambda: [
            "ptb_pos",
            # "IA_ID",
            # "IA_LABEL",
        ]
    )


@register_config(group=GROUP)
@dataclass
class RobertaeyeFQPredNoTFArgs(RoberteyeFQPredArgs):
    word_features: list[str] = field(default_factory=lambda: [])
    # word_features: list[str] = field(
    #     default_factory=lambda: [
    #         "gpt2_surprisal",
    #         "wordfreq_frequency",
    #         "word_length",
    #         "start_of_line",
    #         "end_of_line",
    #         "is_content_word",
    #         "ptb_pos",
    #         "left_dependents_count",
    #         "right_dependents_count",
    #         "distance_to_head",
    #     ]
    # )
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
            # "PARAGRAPH_RT",  # This feature is another level aggregation (paragraph level),
            # thus including it must come with additional paragraph level aggregation of the FF.
            "total_skip",
        ]
    )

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
        ]
    )

    ia_categorical_features: list[str] = field(
        default_factory=lambda: [
            # "ptb_pos",
            # "IA_ID",
            # "IA_LABEL",
        ]
    )


# With PARAGRAPH_RT:
@register_config(group=GROUP)
@dataclass
class RobertaeyeFQPredNoFFwRTArgs(RobertaeyeFQPredNoFFArgs):
    """
    Same as NoFF but with PARAGRAPH_RT
    """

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
            "PARAGRAPH_RT",  # This feature is another level aggregation (paragraph level),
            # thus including it must come with additional paragraph level aggregation of the FF.
            "total_skip",
        ]
    )


@register_config(group=GROUP)
@dataclass
class RobertaeyeFQPredNoWFwRTArgs(RobertaeyeFQPredNoWFArgs):
    """
    Same as NoWF but with PARAGRAPH_RT
    """

    eye_features: list[str] = field(
        default_factory=lambda: [
            "PARAGRAPH_RT",  # This feature is another level aggregation (paragraph level),
        ]
    )


@register_config(group=GROUP)
@dataclass
class RobertaeyeFQPredNoTFwRTArgs(RobertaeyeFQPredNoTFArgs):
    """
    Same as NoTF but with PARAGRAPH_RT
    """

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
            "PARAGRAPH_RT",  # This feature is another level aggregation (paragraph level),
            # thus including it must come with additional paragraph level aggregation of the FF.
            "total_skip",
        ]
    )


# No Fixation Features - Breakdown to subgroups:


@register_config(group=GROUP)
@dataclass
class RobertaeyeFQPrednFFFArgs(RobertaeyeFQPredNoFFwRTArgs):
    """
    No Fixation-Fixation Features
    """

    fixation_features: list[str] = field(
        default_factory=lambda: [
            # "CURRENT_FIX_INDEX",
            # "CURRENT_FIX_DURATION",
            # "CURRENT_FIX_PUPIL",
            # "CURRENT_FIX_X",
            # "CURRENT_FIX_Y",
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
        ]
    )


@register_config(group=GROUP)
@dataclass
class RobertaeyeFQPrednFSFArgs(RobertaeyeFQPredNoFFwRTArgs):
    """
    No Fixation-Saccade Features
    """

    fixation_features: list[str] = field(
        default_factory=lambda: [
            "CURRENT_FIX_INDEX",
            "CURRENT_FIX_DURATION",
            "CURRENT_FIX_PUPIL",
            "CURRENT_FIX_X",
            "CURRENT_FIX_Y",
            # "NEXT_FIX_ANGLE",
            # "NEXT_FIX_INTEREST_AREA_INDEX",
            # "PREVIOUS_FIX_ANGLE",
            # "NEXT_FIX_DISTANCE",
            # "PREVIOUS_FIX_DISTANCE",
            # "NEXT_SAC_AMPLITUDE",
            # "NEXT_SAC_ANGLE",
            # "NEXT_SAC_AVG_VELOCITY",
            # "NEXT_SAC_DURATION",
            # "NEXT_SAC_PEAK_VELOCITY",
        ]
    )


@register_config(group=GROUP)
@dataclass
class RobertaeyeFQPredOnlyTFArgs(RoberteyeFQPredArgs):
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

    fixation_features: list[str] = field(default_factory=lambda: [])
    eye_features: list[str] = field(default_factory=lambda: [])

    # eye_features: list[str] = field(
    #     default_factory=lambda: [
    #         "IA_DWELL_TIME",
    #         "IA_DWELL_TIME_%",
    #         "IA_FIXATION_%",
    #         "IA_FIXATION_COUNT",
    #         "IA_REGRESSION_IN_COUNT",
    #         "IA_REGRESSION_OUT_FULL_COUNT",
    #         "IA_RUN_COUNT",
    #         "IA_FIRST_FIXATION_DURATION",
    #         "IA_FIRST_FIXATION_VISITED_IA_COUNT",
    #         "IA_FIRST_RUN_DWELL_TIME",
    #         "IA_FIRST_RUN_FIXATION_COUNT",
    #         "IA_SKIP",
    #         "IA_REGRESSION_PATH_DURATION",
    #         "IA_REGRESSION_OUT_COUNT",
    #         "IA_SELECTIVE_REGRESSION_PATH_DURATION",
    #         "IA_LAST_FIXATION_DURATION",
    #         "IA_LAST_RUN_DWELL_TIME",
    #         "IA_LAST_RUN_FIXATION_COUNT",
    #         "IA_TOP",
    #         "IA_LEFT",
    #         "IA_FIRST_FIX_PROGRESSIVE",
    #         "normalized_ID",
    #         # "PARAGRAPH_RT",  # This feature is another level aggregation (paragraph level),
    #         # thus including it must come with additional paragraph level aggregation of the FF.
    #         "total_skip",
    #     ]
    # )

    # fixation_features: list[str] = field(
    #     default_factory=lambda: [
    #         "CURRENT_FIX_INDEX",
    #         "CURRENT_FIX_DURATION",
    #         "CURRENT_FIX_PUPIL",
    #         "CURRENT_FIX_X",
    #         "CURRENT_FIX_Y",
    #         "NEXT_FIX_ANGLE",
    #         "NEXT_FIX_INTEREST_AREA_INDEX",
    #         "PREVIOUS_FIX_ANGLE",
    #         "NEXT_FIX_DISTANCE",
    #         "PREVIOUS_FIX_DISTANCE",
    #         "NEXT_SAC_AMPLITUDE",
    #         "NEXT_SAC_ANGLE",
    #         "NEXT_SAC_AVG_VELOCITY",
    #         "NEXT_SAC_DURATION",
    #         "NEXT_SAC_PEAK_VELOCITY",
    #     ]
    # )

    ia_categorical_features: list[str] = field(
        default_factory=lambda: [
            "ptb_pos",
            # "IA_ID",
            # "IA_LABEL",
        ]
    )


@register_config(group=GROUP)
@dataclass
class RobertaeyeFQPredOnlyTFpRTArgs(RoberteyeFQPredArgs):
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
            #         "IA_DWELL_TIME",
            #         "IA_DWELL_TIME_%",
            #         "IA_FIXATION_%",
            #         "IA_FIXATION_COUNT",
            #         "IA_REGRESSION_IN_COUNT",
            #         "IA_REGRESSION_OUT_FULL_COUNT",
            #         "IA_RUN_COUNT",
            #         "IA_FIRST_FIXATION_DURATION",
            #         "IA_FIRST_FIXATION_VISITED_IA_COUNT",
            #         "IA_FIRST_RUN_DWELL_TIME",
            #         "IA_FIRST_RUN_FIXATION_COUNT",
            #         "IA_SKIP",
            #         "IA_REGRESSION_PATH_DURATION",
            #         "IA_REGRESSION_OUT_COUNT",
            #         "IA_SELECTIVE_REGRESSION_PATH_DURATION",
            #         "IA_LAST_FIXATION_DURATION",
            #         "IA_LAST_RUN_DWELL_TIME",
            #         "IA_LAST_RUN_FIXATION_COUNT",
            #         "IA_TOP",
            #         "IA_LEFT",
            #         "IA_FIRST_FIX_PROGRESSIVE",
            #         "normalized_ID",
            "PARAGRAPH_RT",  # This feature is another level aggregation (paragraph level),
            #         # thus including it must come with additional paragraph level aggregation of the FF.
            #         "total_skip",
        ]
    )
    fixation_features: list[str] = field(default_factory=lambda: [])

    # fixation_features: list[str] = field(
    #     default_factory=lambda: [
    #         "CURRENT_FIX_INDEX",
    #         "CURRENT_FIX_DURATION",
    #         "CURRENT_FIX_PUPIL",
    #         "CURRENT_FIX_X",
    #         "CURRENT_FIX_Y",
    #         "NEXT_FIX_ANGLE",
    #         "NEXT_FIX_INTEREST_AREA_INDEX",
    #         "PREVIOUS_FIX_ANGLE",
    #         "NEXT_FIX_DISTANCE",
    #         "PREVIOUS_FIX_DISTANCE",
    #         "NEXT_SAC_AMPLITUDE",
    #         "NEXT_SAC_ANGLE",
    #         "NEXT_SAC_AVG_VELOCITY",
    #         "NEXT_SAC_DURATION",
    #         "NEXT_SAC_PEAK_VELOCITY",
    #     ]
    # )

    ia_categorical_features: list[str] = field(
        default_factory=lambda: [
            "ptb_pos",
            # "IA_ID",
            # "IA_LABEL",
        ]
    )
