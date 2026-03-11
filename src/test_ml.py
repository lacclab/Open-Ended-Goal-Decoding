"""
__summary__:
    Given a list of experiments, where each experiment is a dictionary
    that maps fold_idx to a completed w&b sweep, this script ought to
    1. take the best hyperparameters from each fold (sweep) or from a
       designated run_id if requested,
    2. fit the model on that fold,
    3. save test predictions to file.
"""

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import lightning_fabric as lf
import pandas as pd
import torch
from tap import Tap
from tqdm import tqdm as my_beloved_slave

import wandb
from src import datamodule
from src.configs.constants import MLModelNames, Scaler
from src.configs.data_args import DataArgs
from src.configs.data_path_args import DataPathArgs
from src.configs.main_config import Args, get_model_ml, move_target_column_to_end
from src.configs.model_args.base_model_args import MLModelArgs
from src.configs.model_args.ml_model_specific_args.LogisticRegressionMLArgs import (
    LogRegBL1QPredMLArgs,
    LogRegBL2QPredMLArgs,
)
from src.configs.model_args.ml_model_specific_args.XGBoostMLArgs import (
    XGBoostPairedConsecRereadFullFeaturesMLArgs,
)
from src.configs.tasks import GroupedPredCfg
from src.configs.trainers import TrainerML


class HyperArgs(Tap):
    wandb_project: str = "question-prediction"  # Name of the wandb project to log to.
    wandb_entity: str = "lacc-lab"  # Name of the wandb entity to log to.
    # New optional args to let the user pick a single run or a sweep
    wandb_run_id: str = None  # Provide if you want a single run


@dataclass
class Sweep:
    sweep_id: str
    cfg_of_best: dict
    fold_index: int | None = None


@dataclass
class Experiment:
    experiment_name: str
    sweeps: list[Sweep]
    model_name: MLModelNames
    model_args_class: Callable
    save_folder_name: Path
    data_args_class: Callable


MODEL_ARGS_CLASS_WHEN_SIGNLE_RUN = XGBoostPairedConsecRereadFullFeaturesMLArgs
PRED_CFG = GroupedPredCfg

experiments: list[Experiment] = [
    # Example experiment with 10 folds (reverse-ordered below)
    # Experiment(
    #     experiment_name="xgboost_paired_binary_reread_full_features",
    #     model_name=MLModelNames.XGBOOST,
    #     model_args_class=XGBoostPairedBinaryRereadFullFeaturesMLArgs,
    #     sweeps=[
    #         Sweep(sweep_id="b9ia8zoe", cfg_of_best={}),
    #         # Sweep(sweep_id="l6hri8bb", cfg_of_best={}),
    #         # Sweep(sweep_id="u18woe36", cfg_of_best={}),
    #         # Sweep(sweep_id="n6u8un46", cfg_of_best={}),
    #         # Sweep(sweep_id="o8e81pvi", cfg_of_best={}),
    #         # Sweep(sweep_id="9vbiou7r", cfg_of_best={}),
    #         # Sweep(sweep_id="isi0792n", cfg_of_best={}),
    #         # Sweep(sweep_id="2byio50x", cfg_of_best={}),
    #         # Sweep(sweep_id="ya3h691f", cfg_of_best={}),
    #         # Sweep(sweep_id="hs7qnu7x", cfg_of_best={}),
    #     ],
    # ),
    # Experiment(
    #     experiment_name="XGBoostSyntBinaryRereadReadingSpeedMLArgs_GatheringWRereadWSynthesizedEZPairedFrOnly",
    #     model_name=MLModelNames.XGBOOST,
    #     model_args_class=XGBoostSyntBinaryRereadReadingSpeedMLArgs,
    #     data_args_class=GatheringWRereadWSynthesizedEZPairedFrOnly,
    #     sweeps=[
    #         Sweep(sweep_id="8wzjn1xk", cfg_of_best={}),
    #         Sweep(sweep_id="cc0s44hc", cfg_of_best={}),
    #         Sweep(sweep_id="ibvfw2wa", cfg_of_best={}),
    #         Sweep(sweep_id="3c2n5b25", cfg_of_best={}),
    #         Sweep(sweep_id="b7czmup1", cfg_of_best={}),
    #         Sweep(sweep_id="rsn1662e", cfg_of_best={}),
    #         Sweep(sweep_id="xurw6yql", cfg_of_best={}),
    #         Sweep(sweep_id="0v90ffop", cfg_of_best={}),
    #         Sweep(sweep_id="qdr4gwml", cfg_of_best={}),
    #         Sweep(sweep_id="ifeblarw", cfg_of_best={}),
    #     ],
    # ),
    Experiment(
        experiment_name="QPred_Baseline_1",
        model_name=MLModelNames.LOGISTIC_REGRESSION,
        model_args_class=LogRegBL1QPredMLArgs,
        save_folder_name=Path(
            "ln_shared_data/question-decoding-results/+data=Hunting,+data_path=onestop_v1,+model=LogRegBL1QPredMLArgs,+trainer=CfirMLVanila,trainer.wandb_job_type=hyperparameter_sweep_LogRegBL1QPredMLArgs"
        ),
        sweeps=[
            Sweep(sweep_id="j88dgs1h", cfg_of_best={}),
            Sweep(sweep_id="0bstqrho", cfg_of_best={}),
            Sweep(sweep_id="ioapjw5e", cfg_of_best={}),
            Sweep(sweep_id="buuiyl37", cfg_of_best={}),
            Sweep(sweep_id="txtk46v8", cfg_of_best={}),
            Sweep(sweep_id="kclvuzvd", cfg_of_best={}),
            Sweep(sweep_id="v1ofulce", cfg_of_best={}),
            Sweep(sweep_id="84i9908v", cfg_of_best={}),
            Sweep(sweep_id="pypazibh", cfg_of_best={}),
            Sweep(sweep_id="4h7ch6tb", cfg_of_best={}),
        ],
    ),
    Experiment(
        experiment_name="QPred_Baseline_2",
        model_name=MLModelNames.LOGISTIC_REGRESSION,
        model_args_class=LogRegBL2QPredMLArgs,
        save_folder_name=Path(
            "ln_shared_data/question-decoding-results/+data=Hunting,+data_path=onestop_v1,+model=LogRegBL2QPredMLArgs,+trainer=CfirMLVanila,trainer.wandb_job_type=hyperparameter_sweep_LogRegBL2QPredMLArgs"
        ),
        sweeps=[
            Sweep(sweep_id="849r1q1p", cfg_of_best={}),
            Sweep(sweep_id="gpsfxylt", cfg_of_best={}),
            Sweep(sweep_id="gvztfe7b", cfg_of_best={}),
            Sweep(sweep_id="2cb8e92a", cfg_of_best={}),
            Sweep(sweep_id="7jzgff3a", cfg_of_best={}),
            Sweep(sweep_id="b3dqo1lc", cfg_of_best={}),
            Sweep(sweep_id="itplaiqj", cfg_of_best={}),
            Sweep(sweep_id="octabj3f", cfg_of_best={}),
            Sweep(sweep_id="ebj7hy5m", cfg_of_best={}),
            Sweep(sweep_id="memn36nn", cfg_of_best={}),
        ],
    ),
    # Experiment(
    #     experiment_name="CondPred_LR_ReadingTime",
    #     model_name=MLModelNames.LOGISTIC_REGRESSION,
    #     model_args_class=LogisticRegressionCondPredReadingSpdMLArgs,
    #     save_folder_name=Path(
    #         "+data=NoReread,+data_path=onestop_v1,+model=LogisticRegressionCondPredReadingSpdMLArgs,+trainer=CfirMLVanila,trainer.wandb_job_type=hyperparameter_sweep_LogisticRegressionCondPredReadingSpdMLArgs"
    #     ),
    #     sweeps=[
    #         Sweep(sweep_id="746899dc", cfg_of_best={}),
    #         Sweep(sweep_id="01exwl0l", cfg_of_best={}),
    #         Sweep(sweep_id="v8i7f88r", cfg_of_best={}),
    #         Sweep(sweep_id="sx8qrsm9", cfg_of_best={}),
    #         Sweep(sweep_id="8jxnwp1u", cfg_of_best={}),
    #         Sweep(sweep_id="50hekt3h", cfg_of_best={}),
    #         Sweep(sweep_id="i7y9l1zm", cfg_of_best={}),
    #         Sweep(sweep_id="thzmtsk5", cfg_of_best={}),
    #         Sweep(sweep_id="m8grkyo8", cfg_of_best={}),
    #         Sweep(sweep_id="ji4kznjh", cfg_of_best={}),
    #     ],
    # )
]

# XGBoostPairedBinaryRereadReadingSpeedMLArgs
# sweeps = [
#     Sweep(sweep_id="ohdxutef", cfg_of_best={}),
#     Sweep(sweep_id="xmlf1c62", cfg_of_best={}),
#     Sweep(sweep_id="9r14z2bi", cfg_of_best={}),
#     Sweep(sweep_id="sdno667r", cfg_of_best={}),
#     Sweep(sweep_id="mi0hl6ie", cfg_of_best={}),
#     Sweep(sweep_id="hlzt4oiq", cfg_of_best={}),
#     Sweep(sweep_id="8fx1v7vr", cfg_of_best={}),
#     Sweep(sweep_id="n5du8adu", cfg_of_best={}),
#     Sweep(sweep_id="irmbiqd4", cfg_of_best={}),
#     Sweep(sweep_id="4s374z8n", cfg_of_best={}),
# ]

# XGBoostBinaryRereadReadingSpeedMLArgs
# sweeps = [
#     Sweep(sweep_id="evwv1du3", cfg_of_best={}),
#     Sweep(sweep_id="om3nwd9m", cfg_of_best={}),
#     Sweep(sweep_id="dg7z0rao", cfg_of_best={}),
#     Sweep(sweep_id="bge7u124", cfg_of_best={}),
#     Sweep(sweep_id="1gfby5vs", cfg_of_best={}),
#     Sweep(sweep_id="coz8zma4", cfg_of_best={}),
#     Sweep(sweep_id="hifin06o", cfg_of_best={}),
#     Sweep(sweep_id="3hyuu4uv", cfg_of_best={}),
#     Sweep(sweep_id="40gxkm6l", cfg_of_best={}),
#     Sweep(sweep_id="7kq2i47a", cfg_of_best={}),
# ]

# XGBoostPairedBinaryRereadFullFeaturesMLArgs
# sweeps=[
#     Sweep(sweep_id="gsmqdeeq", cfg_of_best={}),
#     Sweep(sweep_id="tbb53b5w", cfg_of_best={}),
#     Sweep(sweep_id="fqu7s6du", cfg_of_best={}),
#     Sweep(sweep_id="j2lbzrm6", cfg_of_best={}),
#     Sweep(sweep_id="x9l24giz", cfg_of_best={}),
#     Sweep(sweep_id="gwcb5hep", cfg_of_best={}),
#     Sweep(sweep_id="mvvj9wsm", cfg_of_best={}),
#     Sweep(sweep_id="zrtr3h90", cfg_of_best={}),
#     Sweep(sweep_id="n6rug2rj", cfg_of_best={}),
#     Sweep(sweep_id="vila2tzc", cfg_of_best={}),
# ]

# Reverse order of sweeps in each experiment
for exp in experiments:
    exp.sweeps = exp.sweeps[::-1]


def get_config_from_sweep(
    api: wandb.Api, entity: str, project: str, sweep_id: str
) -> dict:
    """
    Fetches the config of the *best run* (by the sweep's objective) from a given sweep_id.
    """
    sweep_path = f"{entity}/{project}/{sweep_id}"
    sweep_obj = api.sweep(sweep_path)
    best_run = sweep_obj.best_run()  # picks the run that best matches the sweep goal
    return best_run.config


def get_config_from_run(api: wandb.Api, entity: str, project: str, run_id: str) -> dict:
    """
    Fetches the config of a single run by run_id.
    """
    run_path = f"{entity}/{project}/{run_id}"
    run_obj = api.run(run_path)
    return run_obj.config


def checks(experiments: list[Experiment]) -> None:
    """
    Basic consistency check: ensure that each sweep_id is unique across experiments.
    """
    sweep_ids = [sweep.sweep_id for exp in experiments for sweep in exp.sweeps]
    assert len(sweep_ids) == len(set(sweep_ids)), "Duplicate sweep IDs found!"


def predict_on_val_and_test(
    model, val_datasets: list, test_datasets: list, regime_names: list
):
    """Predict on all val and test datasets, returning one list of results."""
    results = []
    # Predict on validation datasets
    for _, val_dataset in zip(regime_names, val_datasets):
        results.append(model.predict(val_dataset))

    # Predict on test datasets
    for _, test_dataset in zip(regime_names, test_datasets):
        results.append(model.predict(test_dataset))

    return results


def process_results(
    results: list,
    regime_names: list,
    dm,
    cfg,
    fold_index: int,
):
    """
    Given all results from val and test datasets, build
    a unified DataFrame with all relevant columns.
    """
    group_level_metrics = []

    for index, eval_type_results in enumerate(results):
        # Decide which dataset to use (val vs test)
        if index in [0, 1, 2]:
            ds = dm.val_datasets[index]
        else:
            ds = dm.test_datasets[index % 3]  # index % 3 is 0,1,2 for test

        # Decide whether we have grouped trial keys
        if isinstance(cfg.model.prediction_config, GroupedPredCfg):
            zipped_trial_group_keys = [
                list(map(list, zip(*grouped_keys)))
                for grouped_keys in ds.trial_group_ordered_keys_list
            ]
            items, subjects, test_condition = zip(
                *[(i[5], i[6], i[10]) for i in zipped_trial_group_keys]  # type: ignore
            )
        else:
            items, subjects, test_condition = zip(
                *[(i[5], i[6], i[10]) for i in ds.ordered_key_list]  # type: ignore
            )

        # Unpack model outputs
        preds, probs, y_true, ordered_preds, ordered_probs, ordered_y_true = (
            eval_type_results
        )
        # Probability for class #1
        # probs = probs[:, 1]

        # Identify regime (e.g. 'new_item', 'new_subject', etc.)
        # and whether it's val or test
        eval_regime = regime_names[index % 3]
        eval_type = "val" if index in [0, 1, 2] else "test"

        if preds.ndim == 1:
            binary_labels = y_true
            binary_probs = probs[:, 1]
        else:
            raise NotImplementedError("Multidimensional preds not supported.")

        # Build the DataFrame for each set of results
        # df = pd.DataFrame(
        #     {
        #         "subjects": subjects,
        #         "items": items,
        #         "condition": test_condition,
        #         "binary_label": binary_labels.numpy(),
        #         "binary_prediction_prob": binary_probs.numpy(),
        #         "label": y_true.numpy(),  # type: ignore
        #         "prediction_prob": probs.numpy(),  # type: ignore
        #         "eval_regime": eval_regime,
        #         "eval_type": eval_type,
        #         "fold_index": fold_index,
        #         "ia_query": cfg.data.ia_query,
        #     }
        # )
        df = {
            "subjects": [],
            "items": [],
            "condition": [],
            "binary_label": [],
            "binary_prediction_prob": [],
            "label": [],  # type: ignore
            "prediction_prob": [],  # type: ignore
            "eval_regime": [],
            "eval_type": [],
            "fold_index": [],
            "ia_query": [],
        }

        for i in range(len(subjects)):
            df["subjects"].append(subjects[i])
            df["items"].append(items[i])
            df["condition"].append(test_condition[i])
            df["binary_label"].append(binary_labels[i].item())
            df["binary_prediction_prob"].append(binary_probs[i].item())
            df["label"].append(y_true[i].item())  # type: ignore
            df["prediction_prob"].append(probs[i].tolist())  # type: ignore
            df["eval_regime"].append(eval_regime)
            df["eval_type"].append(eval_type)
            df["fold_index"].append(fold_index)
            df["ia_query"].append(cfg.data.ia_query)

        df = pd.DataFrame(df)

        print(df.head(1))

        group_level_metrics.append(df)

    # Concatenate across all val/test results
    res = pd.concat(group_level_metrics)

    # Compute final columns
    res["binary_prediction"] = (res["binary_prediction_prob"] > 0.5).astype(int)
    res["is_correct"] = (res["binary_label"] == res["binary_prediction"]).astype(int)

    # If we have grouped trial keys, 'items' might be a list of strings; handle accordingly
    if isinstance(cfg.model.prediction_config, GroupedPredCfg):
        # Example: extracting the 'level' from each item in a list
        res["level"] = res["items"].apply(lambda x: [i.split("_")[2] for i in x])
    else:
        # Example: straightforward string split
        res["level"] = res["items"].str.split("_").str[2]

    return res


def main() -> None:
    checks(experiments)

    regime_names = [
        "new_item",
        "new_subject",
        "new_item_and_subject",
        # "all",
    ]  # This order is defined in the data module!

    lf.seed_everything(42)
    torch.set_float32_matmul_precision("high")
    api = wandb.Api()

    hyper_args = HyperArgs().parse_args()

    # If user provided a run_id, we skip the multi-sweep logic and just process that one run
    if hyper_args.wandb_run_id is not None:
        # -------------------------------------
        # Single-run processing logic
        # -------------------------------------
        cfg_of_run = get_config_from_run(
            api,
            entity=hyper_args.wandb_entity,
            project=hyper_args.wandb_project,
            run_id=hyper_args.wandb_run_id,
        )
        fold_index = int(cfg_of_run["data"]["fold_index"])
        data_args = DataArgs(**cfg_of_run["data"])
        data_path_args = DataPathArgs(**cfg_of_run["data_path"])
        print(data_path_args)
        # Convert each path field to a proper Path
        for att in data_path_args.__dict__.keys():
            setattr(data_path_args, att, Path(getattr(data_path_args, att)))
        trainer_args = TrainerML(**cfg_of_run["trainer"])

        # model_params is nested inside the "model" config
        model_params_update = cfg_of_run["model"]["model_params"]
        cfg_of_run["model"].pop("model_params")
        # Construct the ML model args
        # (Change to the appropriate class if you know which model you're dealing with)
        # For demonstration, let's assume XGBoost as above.
        # If you need dynamic resolution, pass it in some other way:
        model_args = MODEL_ARGS_CLASS_WHEN_SIGNLE_RUN(**cfg_of_run["model"])
        replace(model_args.model_params, **model_params_update)

        cfg = Args(
            data=data_args,
            data_path=data_path_args,
            model=model_args,
            trainer=trainer_args,
        )
        cfg.model.prediction_config = PRED_CFG(**cfg.model.prediction_config)
        cfg.data.normalization_type = Scaler.ROBUST_SCALER
        cfg = move_target_column_to_end(cfg=cfg)  # type: ignore

        dm = datamodule.ETDataModuleFast(cfg=cfg)
        dm.prepare_data()
        dm.setup(stage="fit")

        if cfg.model.model_params.class_weights is not None:
            class_weights = dm.train_dataset.ordered_label_counts["count"]
            cfg.model.model_params.class_weights = (
                sum(class_weights) / class_weights
            ).tolist()
            print(f"Class weights: {cfg.model.model_params.class_weights}")

        assert isinstance(cfg.trainer, TrainerML)
        assert isinstance(cfg.model, MLModelArgs)
        model = get_model_ml(trainer_args=cfg.trainer, model_args=cfg.model)

        model.fit(dm=dm)

        dm.setup(stage="predict")  # creates val and test sets

        # Use the new helper to gather predictions
        results = predict_on_val_and_test(
            model=model,
            val_datasets=dm.val_datasets,
            test_datasets=dm.test_datasets,
            regime_names=regime_names,
        )

        # Convert all predictions/results into one DataFrame
        res = process_results(
            results=results,
            regime_names=regime_names,
            dm=dm,
            cfg=cfg,
            fold_index=fold_index,  # from single-run logic
        )

        # Save results
        save_path = "ml_test_results/single_run_trial_level_test_results.csv"
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        res.to_csv(save_path)
        print(f"Single run results saved to {save_path}")

    else:
        # -------------------------------------
        # Use the experiments listed above
        # -------------------------------------
        checks(experiments)

        regime_names = [
            "new_item",
            "new_subject",
            "new_item_and_subject",
            # "all",
        ]

        lf.seed_everything(42)
        torch.set_float32_matmul_precision("high")
        api = wandb.Api()

        # For each experiment
        for exp in experiments:
            group_level_metrics = []
            for sweep in my_beloved_slave(exp.sweeps):
                cfg_of_best = get_config_from_sweep(
                    api,
                    hyper_args.wandb_entity,
                    hyper_args.wandb_project,
                    sweep.sweep_id,
                )
                sweep.cfg_of_best = cfg_of_best
                sweep.fold_index = int(cfg_of_best["data"]["fold_index"])

                data_args = exp.data_args_class(**sweep.cfg_of_best["data"])
                data_path_args = DataPathArgs(**sweep.cfg_of_best["data_path"])
                # for each att in data_path_args, apply Path() to it
                for att in data_path_args.__dict__.keys():
                    try:
                        setattr(data_path_args, att, Path(getattr(data_path_args, att)))
                    except TypeError:
                        print(f"Could not convert {att} to Path, skipping")
                trainer_args = TrainerML(**sweep.cfg_of_best["trainer"])
                model_params_update = sweep.cfg_of_best["model"]["model_params"]
                sweep.cfg_of_best["model"].pop("model_params")
                model_args = exp.model_args_class(**sweep.cfg_of_best["model"])
                replace(model_args.model_params, **model_params_update)
                cfg = Args(
                    data=data_args,
                    data_path=data_path_args,
                    model=model_args,
                    trainer=trainer_args,
                )
                cfg.data.normalization_type = Scaler.ROBUST_SCALER
                cfg = move_target_column_to_end(cfg=cfg)  # type: ignore

                # override project dir
                # +data=NoReread,+data_path=august06,+model=DummyClassifierCondPredMLArgs,+trainer=CfirMLVanila,trainer.wandb_job_type=dummy_cond_pred
                project_dir = exp.save_folder_name
                os.makedirs(project_dir, exist_ok=True)
                cfg.data_path.all_folds_folder = project_dir  # folds will be saved here under the folder name "folds"

                dm = datamodule.ETDataModuleFast(cfg=cfg)
                dm.prepare_data()
                dm.setup(stage="fit")

                if cfg.model.model_params.class_weights is not None:
                    class_weights = dm.train_dataset.ordered_label_counts["count"]
                    cfg.model.model_params.class_weights = (
                        sum(class_weights) / class_weights
                    ).tolist()
                    print(f"Class weights: {cfg.model.model_params.class_weights}")

                assert isinstance(cfg.trainer, TrainerML)
                assert isinstance(cfg.model, MLModelArgs)
                model = get_model_ml(trainer_args=cfg.trainer, model_args=cfg.model)

                model.fit(dm=dm)

                dm.setup(stage="predict")  # creates val and test sets

                # Predict
                results = predict_on_val_and_test(
                    model=model,
                    val_datasets=dm.val_datasets,
                    test_datasets=dm.test_datasets,
                    regime_names=regime_names,
                )

                # Convert the predictions to a DataFrame
                # Here, you might have `sweep.fold_index` instead of a single-run `fold_index`
                res = process_results(
                    results=results,
                    regime_names=regime_names,
                    dm=dm,
                    cfg=cfg,
                    fold_index=sweep.fold_index,  # from multi-run logic
                )

                group_level_metrics.append(res)

            # Concatenate results across multiple sweeps if needed
            final_res = pd.concat(group_level_metrics)

            # Save final DataFrame
            save_path = project_dir / "trial_level_test_results.csv"
            final_res.to_csv(save_path)
            print(f"{exp.experiment_name} results saved to {save_path}")


if __name__ == "__main__":
    main()
