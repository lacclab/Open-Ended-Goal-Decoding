from datetime import timedelta
from pathlib import Path

import lightning.pytorch as pl
import lightning.pytorch.callbacks as pl_callbacks
from lightning.pytorch.loggers.wandb import WandbLogger
from peft import LoraConfig, get_peft_model

import wandb

# from lightning.pytorch.strategies import DDPStrategy
from src.configs.constants import BackboneNames, Precision, RunModes
from src.configs.main_config import Args
from src.configs.trainers import Base


class StageManager:
    def __init__(self, stage_epochs):
        self.stage_epochs = stage_epochs
        self.stage_boundaries = []
        cumulative = 0
        for epochs in stage_epochs:
            self.stage_boundaries.append((cumulative, cumulative + epochs))
            cumulative += epochs

        self.total_epochs = cumulative
        self.current_stage = -1  # Will trigger first stage switch

    def get_stage_info(self, current_epoch):
        """Get stage information for the current epoch"""
        for stage_idx, (start, end) in enumerate(self.stage_boundaries):
            if start <= current_epoch < end:
                epoch_in_stage = current_epoch - start
                return stage_idx, epoch_in_stage

        # Beyond all stages - stay in last stage
        last_stage = len(self.stage_epochs) - 1
        last_stage_start = self.stage_boundaries[-1][0]
        epoch_in_stage = current_epoch - last_stage_start
        return last_stage, epoch_in_stage

    def should_switch_stage(self, current_epoch):
        """Check if we need to switch stages"""
        new_stage, _ = self.get_stage_info(current_epoch)
        if new_stage != self.current_stage:
            self.current_stage = new_stage
            return True
        return False


class MultimodalStageTrainingCallback(pl.Callback):
    def __init__(
        self,
        stage_epochs=[20, 20, 20],  # Total: 38 epochs
        lora_config=None,
        learning_rates=[5e-5, 3e-5, 1e-5],
    ):
        self.stage_manager = StageManager(stage_epochs)
        self.learning_rates = learning_rates
        self.epoch_in_stage = 0

        # Validation
        if len(learning_rates) != len(stage_epochs):
            raise ValueError("Number of learning rates must match number of stages")

        # Default LoRA configuration for Qwen2
        self.lora_config = lora_config or LoraConfig(
            task_type="CAUSAL_LM",
            inference_mode=False,
            r=8,  # rank
            lora_alpha=16,
            lora_dropout=0.1,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )

    def on_train_epoch_start(self, trainer, pl_module):
        current_epoch = trainer.current_epoch

        if self.stage_manager.should_switch_stage(current_epoch):
            stage_idx, epoch_in_stage = self.stage_manager.get_stage_info(current_epoch)
            self._switch_to_stage(stage_idx, pl_module, trainer)
            self.epoch_in_stage = epoch_in_stage

            print(f"\n=== Epoch {current_epoch}: Switched to Stage {stage_idx + 1} ===")
            print(f"Epoch {epoch_in_stage} within current stage")

    def _switch_to_stage(self, stage, pl_module, trainer):
        """Switch to the specified training stage"""

        if stage == 0:  # Stage 1: Eye-movement encoder only
            self._setup_stage_1(pl_module, trainer)
        elif stage == 1:  # Stage 2: Adapter training
            self._setup_stage_2(pl_module, trainer)
        elif stage == 2:  # Stage 3: LoRA fine-tuning
            self._setup_stage_3(pl_module, trainer)
        else:
            raise ValueError(f"Unknown stage: {stage}. Available stages: 0, 1, 2")

    def _setup_stage_1(self, pl_module, trainer):
        """Stage 1: Train eye-movement encoder only"""
        # Freeze everything except eye-movement encoder
        for name, param in pl_module.named_parameters():
            if "model.vision_tower" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

        # Update learning rate
        for param_group in trainer.optimizers[0].param_groups:
            param_group["lr"] = self.learning_rates[0]

        print("Stage 1: Training eye-movement encoder (vision_tower)")
        self._print_trainable_params(pl_module)

    def _setup_stage_2(self, pl_module, trainer):
        """Stage 2: Train multimodal adapter"""
        # Freeze encoders, unfreeze adapter
        for name, param in pl_module.named_parameters():
            if "model.multi_modal_projector" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

        # Update learning rate
        for param_group in trainer.optimizers[0].param_groups:
            param_group["lr"] = self.learning_rates[1]

        print("Stage 2: Training multimodal adapter (multi_modal_projector)")
        self._print_trainable_params(pl_module)

    def _setup_stage_3(self, pl_module, trainer):
        """Stage 3: LoRA fine-tuning of Qwen2 LLM"""
        # Apply LoRA to the LLM
        if not hasattr(pl_module, "lora_applied"):
            pl_module.model.language_model = get_peft_model(
                pl_module.model.language_model, self.lora_config
            )
            pl_module.lora_applied = True
            print("LoRA adapters applied to LLM")

        # Freeze everything except LoRA parameters and keep adapter trainable
        for name, param in pl_module.named_parameters():
            if "lora_" in name or "model.multi_modal_projector" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

        # Update learning rate - smaller for LLM
        for param_group in trainer.optimizers[0].param_groups:
            param_group["lr"] = self.learning_rates[2]

        print("Stage 3: LoRA fine-tuning of LLM + Adapter")
        self._print_trainable_params(pl_module)

    def _print_trainable_params(self, pl_module):
        """Print the number of trainable parameters"""
        trainable = sum(p.numel() for p in pl_module.parameters() if p.requires_grad)
        total = sum(p.numel() for p in pl_module.parameters())
        percentage = 100 * trainable / total if total > 0 else 0
        print(f"Trainable parameters: {trainable:,} / {total:,} ({percentage:.2f}%)")


def update_cfg_with_wandb(cfg: Args) -> Args:
    print("Overwriting args with wandb config")

    def validate_and_setattr(obj, attr_name, value):
        if not hasattr(obj, attr_name):
            raise AttributeError(
                f"Attribute '{attr_name}' does not exist in {obj.__class__.__name__}"
            )
        setattr(obj, attr_name, value)

    for key, value in wandb.config.items():
        if isinstance(value, dict):
            if not hasattr(cfg, key):
                raise AttributeError(
                    f"Attribute '{key}' does not exist in {cfg.__class__.__name__}"
                )
            sub_cfg = getattr(cfg, key)

            for sub_key, sub_value in value.items():
                if isinstance(sub_value, dict):
                    if not hasattr(sub_cfg, sub_key):
                        raise AttributeError(
                            f"Attribute '{sub_key}' does not exist in {key}"
                        )
                    sub_sub_cfg = getattr(sub_cfg, sub_key)

                    for sub_sub_key, sub_sub_value in sub_value.items():
                        print(
                            f"Setting cfg.{key}.{sub_key}.{sub_sub_key} to {sub_sub_value}"
                        )
                        validate_and_setattr(sub_sub_cfg, sub_sub_key, sub_sub_value)
                else:
                    print(f"Setting cfg.{key}.{sub_key} to {sub_value}")
                    validate_and_setattr(sub_cfg, sub_key, sub_value)
        else:
            print(f"Setting cfg.{key} to {value}")
            validate_and_setattr(cfg, key, value)

    cfg.model.text_dim = (
        768 if cfg.model.backbone == BackboneNames.ROBERTA_BASE else 1024
    )
    print(f"Setting cfg.model.text_dim to {cfg.model.text_dim}")

    return cfg


def setup_logger(
    wandb_project: str, wandb_entity: str, wandb_job_type: str
) -> WandbLogger:
    return WandbLogger(
        project=wandb_project,
        entity=wandb_entity,
        job_type=wandb_job_type,
    )


def setup_llava_callback(
    freeze_ml: bool = True, unfreeze_epoch: int = 3, use_lora: bool = True
) -> MultimodalStageTrainingCallback:
    return MultimodalStageTrainingCallback()


def setup_callbacks(
    dir_path: Path,
    early_stopping_patience: int,
    max_time: None | str | timedelta | dict[str, int],
    optimize_for_loss: bool,
) -> list[pl_callbacks.Callback]:
    if optimize_for_loss:
        monitor_metric = "Loss/val_weighted_average"
        mode = "min"
        checkpoint_callback = pl_callbacks.ModelCheckpoint(
            monitor=monitor_metric,
            mode=mode,
            filename="{epoch:02d}-lowest_loss_val_weighted_average-{Loss/val_weighted_average:.4f}",
            dirpath=dir_path,
            auto_insert_metric_name=False,
            verbose=True,
            enable_version_counter=False,
        )
    else:
        monitor_metric = "Classless_Accuracy/val_best_epoch_weighted_average"
        mode = "max"
        checkpoint_callback = pl_callbacks.ModelCheckpoint(
            monitor=monitor_metric,
            mode=mode,
            filename="{epoch:02d}-highest_classless_accuracy_val_weighted_average-{Classless_Accuracy/val_best_epoch_weighted_average:.4f}",
            dirpath=dir_path,
            auto_insert_metric_name=False,
            verbose=True,
            enable_version_counter=False,
        )

    earlystopping = pl_callbacks.EarlyStopping(
        monitor=monitor_metric,
        patience=early_stopping_patience,
        mode=mode,
    )

    lr_monitor = pl_callbacks.LearningRateMonitor(logging_interval="step")

    model_summary = pl_callbacks.RichModelSummary(max_depth=4)

    timer = pl_callbacks.Timer(duration=max_time, interval="epoch")

    return [
        checkpoint_callback,
        earlystopping,
        lr_monitor,
        model_summary,
        # pl_callbacks.RichProgressBar(),
        timer,
    ]


def configure_trainer(
    args: Base,
    callbacks: list,
    logger: WandbLogger | None = None,
    accumulate_grad_batches: int = 1,
) -> pl.Trainer:
    precision: Precision = args.precision
    log_every_n_steps = (
        1  # TODO this might be slowing down training, check if we can increase this
    )

    max_epochs = args.max_epochs
    devices = args.devices
    detect_anomaly = False
    limit_test_batches = None
    limit_val_batches = None
    limit_train_batches = None
    num_sanity_val_steps = 0
    fast_dev_run = False

    if args.run_mode == RunModes.DEBUG:
        max_epochs = 40
        limit_train_batches = 10
        limit_val_batches = 2
        limit_test_batches = 2
        num_sanity_val_steps = 2
        detect_anomaly = True
    elif args.run_mode == RunModes.FAST_DEV_RUN:
        fast_dev_run = True

    print(f"##### Running on devices: {devices} #####")
    print(f"##### Running with precision: {precision} #####")
    print(f"##### Running with max_epochs: {max_epochs} #####")

    return pl.Trainer(
        precision=precision,  # type: ignore
        max_epochs=max_epochs,
        callbacks=callbacks,
        accelerator=args.accelerator,
        profiler=args.profiler,
        # devices=2,
        # strategy=DDPStrategy(find_unused_parameters=True),
        devices=devices,
        log_every_n_steps=log_every_n_steps,
        logger=logger,
        detect_anomaly=detect_anomaly,
        limit_train_batches=limit_train_batches,
        limit_val_batches=limit_val_batches,
        limit_test_batches=limit_test_batches,
        num_sanity_val_steps=num_sanity_val_steps,
        fast_dev_run=fast_dev_run,
        gradient_clip_val=args.gradient_clip_val,
        accumulate_grad_batches=accumulate_grad_batches,
        deterministic=True,
    )
