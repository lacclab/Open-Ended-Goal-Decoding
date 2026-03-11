"""Configuration file for the model, trainer, data paths and data."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from src.configs.data_args import DataArgs
from src.configs.data_path_args import DataPathArgs
from src.configs.model_args.base_model_args import BaseModelArgs, MLModelArgs
from src.configs.trainers import BaseTrainer, TrainerML
from src.models.ahn_baseline import AhnCNNModel, AhnRNNModel
from src.models.base_model import BaseModel
from src.models.beyelstm_model import BEyeLSTMModel
from src.models.eyettention_model import EyettentionModel
from src.models.fixation_sequence_encoder_model import FixationSeqEncoderModel
from src.models.fixations_transformer_model import FixationsTransformerModel
from src.models.fse_model import FSEModel
from src.models.haller_with_ff_model import HallerWithFFModel
from src.models.lit_model import LitModel
from src.models.llava_onevision_model import LlavaOneStopModel
from src.models.mag_model import MAGModel
from src.models.mlp_model import MLPModel
from src.models.models_ml import (
    BaseMLModel,
    DummyClassifierMLModel,
    KNearestNeighborsMLModel,
    LogisticRegressionMLModel,
    SupportVectorMachineMLModel,
    XGBoostMLModel,
)
from src.models.plm_as_f_model import PLMASFModel
from src.models.plm_as_model import PLMASModel
from src.models.post_fusion_model import PostFusionModel
from src.models.roberteye_model import RoBERTeyeModel
from src.models.STeM_model import STeMModel
from src.models.total_rt_mlp import TotalRtMLP


@dataclass
class Args:
    """
    Configuration class for the model, trainer, data paths, and data.

    Attributes:
        data_path (DataPathArgs): Configuration for data paths.
        model (BaseModelArgs): Configuration for the model.
        trainer (BaseTrainer): Configuration for the trainer.
        data (DataArgs): Configuration for the data.
        eval_path (str | None): Path for evaluation.
        hydra (Any): Configuration for Hydra.
    """

    data_path: DataPathArgs = field(default_factory=DataPathArgs)
    model: BaseModelArgs = field(default_factory=BaseModelArgs)
    trainer: BaseTrainer = field(default_factory=BaseTrainer)
    data: DataArgs = field(default_factory=DataArgs)
    eval_path: str | None = None
    # https://hydra.cc/docs/1.3/configure_hydra/workdir/
    hydra: Any = field(
        default_factory=lambda: {
            "run": {
                "dir": "outputs/${hydra:job.override_dirname}/fold_index=${data.fold_index}"
            },
            "sweep": {
                "dir": "cross_validation_runs",
                # https://github.com/facebookresearch/hydra/issues/1786#issuecomment-1017005470
                "subdir": "${hydra:job.override_dirname}/fold_index=${data.fold_index}",
            },
            "job": {
                "config": {
                    "override_dirname": {
                        # Don't include fold_index and devices in the directory name
                        "exclude_keys": [
                            "data.fold_index",
                            "trainer.devices",
                            # "model.freeze",
                            # "trainer.learning_rate",
                            # "eye_projection_dropout",
                        ]
                    }
                }
            },
        }
    )


class ModelMapping(Enum):
    """
    Enum for mapping model names to model classes.
    """

    LIT_MODEL = LitModel
    MLP_MODEL = MLPModel
    MAG_MODEL = MAGModel
    FSE_MODEL = FSEModel
    TOTAL_RT_MPL_MODEL = TotalRtMLP
    ROBERTEYE_MODEL = RoBERTeyeModel
    AHN_CNN_MODEL = AhnCNNModel
    AHN_RNN_MODEL = AhnRNNModel
    BEYELSTM_MODEL = BEyeLSTMModel
    EYETTENTION_MODEL = EyettentionModel
    POSTFUSION_MODEL = PostFusionModel
    PLMAS_MODEL = PLMASModel
    PLMASF_MODEL = PLMASFModel
    FIXATION_SEQUENCE_ENCODER_MODEL = FixationSeqEncoderModel
    HALLER_W_FF_MODEL = HallerWithFFModel
    FIXATIONS_TRANSFORMER_MODEL = FixationsTransformerModel
    STEM_MODEL = STeMModel
    LLAVAA_ONESTOP_MODEL = LlavaOneStopModel

    # ML models
    LOGISTIC_REGRESSION = LogisticRegressionMLModel
    KNN = KNearestNeighborsMLModel
    DUMMY_CLASSIFIER = DummyClassifierMLModel
    SVM = SupportVectorMachineMLModel
    XGBOOST = XGBoostMLModel


def get_model(cfg: Args) -> BaseModel:
    """
    Returns a model based on the model name.

    Args:
        cfg (Args): Configuration object containing model parameters.

    Returns:
        BaseModel: An instance of the model class.
    """
    model_class = ModelMapping[cfg.model.model_params.model_name].value
    return model_class(
        trainer_args=cfg.trainer,
        model_args=cfg.model,  # type: ignore
        data_args=cfg.data,  # type: ignore
        data_path_args=cfg.data_path,  # type: ignore
    )


def get_model_ml(trainer_args: TrainerML, model_args: MLModelArgs) -> BaseMLModel:
    """
    Returns a machine learning model based on the model name.

    Args:
        trainer_args (TrainerML): Configuration for the trainer.
        model_args (MLModelArgs): Configuration for the machine learning model.

    Returns:
        BaseMLModel: An instance of the machine learning model class.
    """
    model_class = ModelMapping[model_args.model_params.model_name].value
    return model_class(trainer_args=trainer_args, model_args=model_args)  # type: ignore


def move_target_column_to_end(cfg: Args) -> Args:
    """
    Moves the target column to the end of the groupby_columns list.

    Args:
        cfg (Args): Configuration object containing data parameters.

    Returns:
        Args: Updated configuration object with the target column moved to the end.
    """
    if cfg.model.prediction_config.target_column in cfg.data.groupby_columns:
        # put cfg.model.target_column at the end of the list (important for the line in datasets:
        # `labels = [ key_[-1] for key_ in self.ordered_key_list]`)
        cfg.data.groupby_columns.remove(cfg.model.prediction_config.target_column)
    cfg.data.groupby_columns.append(cfg.model.prediction_config.target_column)

    return cfg
