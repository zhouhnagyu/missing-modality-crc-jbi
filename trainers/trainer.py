import logging
import os
from pathlib import Path
from typing import Any

import torch
try:
    from omegaconf import DictConfig
except Exception:  # pragma: no cover - optional at runtime for type hints only
    from typing import Any as DictConfig
from torch.utils.data import DataLoader

from datasets.base_dataset import MultimodalCRCDataset
from evaluation.metrics import classification_metrics, concordance_index
from models.mmrf import MMRF
from .losses import MMRFLoss
from .missing_mask import MissingMaskGenerator

logger = logging.getLogger(__name__)

try:
    import wandb
except Exception:  # pragma: no cover - optional dependency
    wandb = None


def _move_to_device(data: Any, device: torch.device) -> Any:
    if isinstance(data, torch.Tensor):
        return data.to(device)
    if isinstance(data, dict):
        return {key: _move_to_device(value, device) for key, value in data.items()}
    return data


def _unpack_batch(batch: tuple) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, torch.Tensor], list[str], torch.Tensor | None]:
    if len(batch) == 5:
        features, mask, labels, sample_ids, padding_mask = batch
        return features, mask, labels, sample_ids, padding_mask
    if len(batch) != 4:
        raise ValueError("Expected batch to have 4 or 5 elements")
    features, mask, labels, sample_ids = batch
    padding_mask = None
    if isinstance(features, dict):
        padding_mask = features.pop("path_padding_mask", None)
    return features, mask, labels, sample_ids, padding_mask


class _NullRun:
    def log(self, *_args, **_kwargs) -> None:
        return None

    def finish(self) -> None:
        return None


def _resolve_num_workers(requested_workers: int) -> int:
    if os.name == "nt" and requested_workers > 0:
        logger.warning(
            "Windows detected; forcing DataLoader num_workers from %d to 0 to avoid shared memory mapping failures.",
            requested_workers,
        )
        return 0
    return max(0, requested_workers)


def _resolve_pin_memory(device: torch.device) -> bool:
    if os.name == "nt":
        logger.warning("Windows detected; disabling DataLoader pin_memory for training stability.")
        return False
    return device.type == "cuda"


class MMRFTrainer:
    """Training pipeline for MMRF model.

    Handles: optimizer setup, missing modality simulation, multi-task loss,
    mixed precision training, early stopping, checkpoint management, wandb logging.

    Args:
        model: MMRF model instance
        train_dataset: Training dataset
        val_dataset: Validation dataset
        config: Full config object
    """

    def __init__(self, model: MMRF, train_dataset: MultimodalCRCDataset,
                 val_dataset: MultimodalCRCDataset, config: DictConfig) -> None:
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.config = config
        self.device = torch.device(
            "cuda" if str(config.device).startswith("cuda") and torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)

        train_cfg = config.training
        self.num_workers = _resolve_num_workers(int(config.num_workers))
        self.loader_pin_memory = _resolve_pin_memory(self.device)
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=train_cfg.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.loader_pin_memory,
            collate_fn=train_dataset.collate_fn,
        )
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=train_cfg.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.loader_pin_memory,
            collate_fn=val_dataset.collate_fn,
        )

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(train_cfg.optimizer.lr),
            weight_decay=float(train_cfg.optimizer.weight_decay),
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=int(train_cfg.scheduler.T_0),
            T_mult=int(train_cfg.scheduler.T_mult),
        )
        self.criterion = MMRFLoss(
            lambda_cls=float(config.loss.lambda_cls),
            lambda_align=float(config.loss.lambda_align),
            lambda_recon=float(config.loss.lambda_recon),
        )
        self.mask_generator = MissingMaskGenerator(
            strategy=str(train_cfg.mask_strategy),
            num_modalities=int(config.model.num_modalities),
            drop_rate=float(train_cfg.mask_drop_rate),
            warmup_epochs=int(train_cfg.mask_warmup_epochs),
            max_drop_rate=float(train_cfg.mask_max_drop_rate),
        )
        use_amp = bool(train_cfg.mixed_precision) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        self.use_amp = use_amp

        self.checkpoint_dir = Path(config.logging.save_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.best_metric = float("-inf")
        self.best_metrics: dict[str, float] = {}
        self.epochs_without_improvement = 0
        self.patience = int(train_cfg.early_stopping.patience)
        self.monitor = str(train_cfg.early_stopping.monitor)
        self.last_completed_epoch = -1

        self.wandb_run = _NullRun()
        if wandb is not None:
            try:
                self.wandb_run = wandb.init(
                    project=str(config.logging.wandb_project),
                    entity=config.logging.wandb_entity,
                    config={"seed": int(config.seed)},
                    reinit=True,
                )
            except Exception:  # pragma: no cover - optional online logging
                logger.warning("wandb init failed; continuing without external logging.")

    def _classification_metric_names(self) -> list[str]:
        return list(self.model.classification_tasks.keys())

    def train(self, num_epochs: int, start_epoch: int = 0) -> dict:
        """Run full training loop. Returns best validation metrics."""
        for epoch in range(start_epoch, num_epochs):
            train_metrics = self._train_epoch(epoch)
            val_metrics = self.validate()
            self.scheduler.step(epoch + 1)

            metrics = {f"train/{k}": v for k, v in train_metrics.items()}
            metrics.update({f"val/{k}": v for k, v in val_metrics.items()})
            metrics["lr"] = float(self.optimizer.param_groups[0]["lr"])
            self.wandb_run.log(metrics)

            monitor_value = float(val_metrics.get(self.monitor.replace("val_", ""), float("-inf")))
            if monitor_value > self.best_metric:
                self.best_metric = monitor_value
                self.best_metrics = val_metrics
                self.epochs_without_improvement = 0
                self.save_checkpoint(self.checkpoint_dir / "best_model.pt", epoch=epoch)
            else:
                self.epochs_without_improvement += 1

            self.last_completed_epoch = epoch
            self.save_checkpoint(self.checkpoint_dir / "last_model.pt", epoch=epoch)

            logger.info(
                "Epoch %d/%d - train_loss=%.4f val_c_index=%.4f",
                epoch + 1,
                num_epochs,
                train_metrics.get("loss", float("nan")),
                val_metrics.get("c_index", float("nan")),
            )
            if self.epochs_without_improvement >= self.patience:
                logger.info("Early stopping triggered at epoch %d", epoch + 1)
                break

        self.wandb_run.finish()
        return self.best_metrics

    def _train_epoch(self, epoch: int) -> dict[str, float]:
        """One training epoch. Returns average losses."""
        self.model.train()
        total_metrics = {"loss": 0.0, "surv": 0.0, "cls": 0.0, "align": 0.0, "recon": 0.0}
        num_batches = 0

        for batch in self.train_loader:
            features, real_mask, labels, _sample_ids, padding_mask = _unpack_batch(batch)
            features = _move_to_device(features, self.device)
            labels = _move_to_device(labels, self.device)
            real_mask = real_mask.to(self.device).float()
            if padding_mask is not None:
                padding_mask = padding_mask.to(self.device)

            train_mask = self.mask_generator(real_mask.size(0), epoch).to(self.device)
            effective_mask = (real_mask * train_mask).float()
            empty_rows = effective_mask.sum(dim=1) == 0
            if empty_rows.any():
                effective_mask[empty_rows] = real_mask[empty_rows]

            self.optimizer.zero_grad(set_to_none=True)
            autocast_enabled = self.use_amp
            with torch.autocast(
                device_type=self.device.type,
                enabled=autocast_enabled,
                dtype=torch.float16 if self.device.type == "cuda" else torch.bfloat16,
            ):
                output = self.model(
                    features,
                    effective_mask,
                    padding_mask=padding_mask,
                    available_mask=real_mask,
                )
                losses = self.criterion(output, labels, effective_mask)

            if self.scaler.is_enabled():
                self.scaler.scale(losses["total"]).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                losses["total"].backward()
                self.optimizer.step()

            total_metrics["loss"] += float(losses["total"].detach().cpu())
            total_metrics["surv"] += float(losses["surv"].detach().cpu())
            total_metrics["cls"] += float(losses["cls"].detach().cpu())
            total_metrics["align"] += float(losses["align"].detach().cpu())
            total_metrics["recon"] += float(losses["recon"].detach().cpu())
            num_batches += 1

        if num_batches == 0:
            return total_metrics
        return {key: value / num_batches for key, value in total_metrics.items()}

    def validate(self, dataset: MultimodalCRCDataset | None = None,
                 mask_strategy: str = "full") -> dict[str, float]:
        """Evaluate model. Returns metrics dict."""
        eval_dataset = dataset or self.val_dataset
        loader = self.val_loader if eval_dataset is self.val_dataset else DataLoader(
            eval_dataset,
            batch_size=self.config.training.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.loader_pin_memory,
            collate_fn=eval_dataset.collate_fn,
        )

        self.model.eval()
        all_hazards = []
        all_times = []
        all_events = []
        task_logits: dict[str, list[torch.Tensor]] = {task: [] for task in self._classification_metric_names()}
        task_targets: dict[str, list[torch.Tensor]] = {task: [] for task in self._classification_metric_names()}

        with torch.no_grad():
            for batch in loader:
                features, real_mask, labels, _sample_ids, padding_mask = _unpack_batch(batch)
                features = _move_to_device(features, self.device)
                labels = _move_to_device(labels, self.device)
                real_mask = real_mask.to(self.device).float()
                if mask_strategy == "full":
                    mask = real_mask
                else:
                    simulated = MissingMaskGenerator(
                        strategy=mask_strategy,
                        num_modalities=int(self.config.model.num_modalities),
                        drop_rate=float(self.config.training.mask_drop_rate),
                    )(real_mask.size(0)).to(self.device)
                    mask = (real_mask * simulated).float()
                    empty_rows = mask.sum(dim=1) == 0
                    if empty_rows.any():
                        mask[empty_rows] = real_mask[empty_rows]

                if padding_mask is not None:
                    padding_mask = padding_mask.to(self.device)
                output = self.model(
                    features,
                    mask,
                    padding_mask=padding_mask,
                    available_mask=real_mask,
                )
                all_hazards.append(output["hazard"].detach().cpu())
                all_times.append(labels["os_time"].detach().cpu())
                all_events.append(labels["os_event"].detach().cpu())
                for task_name in self._classification_metric_names():
                    logits = output["task_logits"][task_name].detach().cpu()
                    task_logits[task_name].append(logits)
                    target = labels.get(task_name)
                    if target is None:
                        target = torch.full((logits.shape[0],), -1, dtype=torch.long)
                    else:
                        target = target.detach().cpu().reshape(-1)
                    task_targets[task_name].append(target)

        hazards = torch.cat(all_hazards, dim=0)
        times = torch.cat(all_times, dim=0)
        events = torch.cat(all_events, dim=0)
        metrics = {
            "c_index": concordance_index(hazards, times, events),
        }
        for task_name in self._classification_metric_names():
            logits = torch.cat(task_logits[task_name], dim=0)
            targets = torch.cat(task_targets[task_name], dim=0)
            task_metrics = classification_metrics(logits, targets)
            metrics[f"{task_name}_accuracy"] = float(task_metrics["accuracy"])
            metrics[f"{task_name}_auroc"] = float(task_metrics["auroc"])
            metrics[f"{task_name}_f1_macro"] = float(task_metrics["f1_macro"])
        return metrics

    def save_checkpoint(self, path: Path, epoch: int) -> None:
        payload = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "best_metric": self.best_metric,
            "best_metrics": self.best_metrics,
            "epoch": int(epoch),
            "epochs_without_improvement": int(self.epochs_without_improvement),
            "config": self.config,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)

    def load_checkpoint(self, path: Path) -> int:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.scheduler.load_state_dict(checkpoint["scheduler"])
        if "scaler" in checkpoint and checkpoint["scaler"] and self.scaler.is_enabled():
            self.scaler.load_state_dict(checkpoint["scaler"])
        self.best_metric = float(checkpoint.get("best_metric", float("-inf")))
        self.best_metrics = dict(checkpoint.get("best_metrics", {}))
        self.epochs_without_improvement = int(checkpoint.get("epochs_without_improvement", 0))
        self.last_completed_epoch = int(checkpoint.get("epoch", -1))
        return self.last_completed_epoch + 1

