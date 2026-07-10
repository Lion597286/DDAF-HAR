import copy
import csv
import itertools
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score


def get_device(gpu=None):
    if torch.cuda.is_available():
        return torch.device(f"cuda:{gpu}" if gpu is not None else "cuda:0")
    return torch.device("cpu")


def calculate_metrics(labels, logits):
    predictions = np.argmax(logits, axis=1)
    accuracy = float(np.mean(predictions == labels))
    macro_f1 = float(f1_score(labels, predictions, average="macro"))
    return accuracy, macro_f1


def balanced_device_mask(inputs, node_num, min_missing, max_missing):
    batch_size, seq_len, total_dim = inputs.shape
    node_dim = total_dim // node_num
    x = inputs.reshape(batch_size, seq_len, node_num, node_dim).permute(0, 2, 1, 3).clone()
    levels = torch.arange(min_missing, max_missing + 1, device=inputs.device)
    repeats = int(np.ceil(batch_size / len(levels)))
    missing_counts = levels.repeat(repeats)[:batch_size]
    missing_counts = missing_counts[torch.randperm(batch_size, device=inputs.device)]
    for index in range(batch_size):
        count = int(missing_counts[index].item())
        drop_ids = torch.randperm(node_num, device=inputs.device)[:count]
        x[index, drop_ids, :, :] = 0.0
    return x.permute(0, 2, 1, 3).reshape(batch_size, seq_len, total_dim)


def fixed_device_mask(inputs, node_num, drop_devices):
    if not drop_devices:
        return inputs
    batch_size, seq_len, total_dim = inputs.shape
    node_dim = total_dim // node_num
    x = inputs.reshape(batch_size, seq_len, node_num, node_dim).permute(0, 2, 1, 3).clone()
    x[:, list(drop_devices), :, :] = 0.0
    return x.permute(0, 2, 1, 3).reshape(batch_size, seq_len, total_dim)


def write_csv(path, rows, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class ExperimentTrainer:
    def __init__(self, config, device, output_dir):
        self.config = config
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.use_amp = bool(config.use_amp and device.type == "cuda")
        if device.type == "cuda":
            torch.backends.cudnn.benchmark = bool(config.cudnn_benchmark)
            torch.backends.cuda.matmul.allow_tf32 = bool(config.allow_tf32)
            torch.backends.cudnn.allow_tf32 = bool(config.allow_tf32)

    def pretrain(self, model, train_loader, valid_loader, checkpoint_path):
        model = model.to(self.device)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.config.pretrain_lr,
            weight_decay=self.config.weight_decay,
        )
        scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)
        best_loss = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        patience_counter = 0
        history = []
        criterion = nn.MSELoss(reduction="mean")
        for epoch in range(1, self.config.pretrain_epochs + 1):
            model.set_pretrain_progress(epoch, self.config.pretrain_epochs)
            model.train()
            loss_sum = 0.0
            for inputs, _ in train_loader:
                inputs = inputs.to(self.device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=self.use_amp):
                    output = model(inputs)
                    temporal_loss = criterion(output["pred_temporal"], output["target_temporal"])
                    loss = (
                        temporal_loss
                        + self.config.spatial_reconstruction_weight * output["spatial_reconstruction_loss"]
                        + self.config.consistency_weight * output["consistency_loss"]
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.config.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                loss_sum += loss.item()
            train_loss = loss_sum / len(train_loader)
            should_evaluate = epoch % self.config.pretrain_eval_interval == 0 or epoch == self.config.pretrain_epochs
            if should_evaluate:
                valid_loss = self.evaluate_pretrain(model, valid_loader)
                print(
                    f"Pretrain {epoch}/{self.config.pretrain_epochs}: "
                    f"train_loss={train_loss:.4f}, valid_loss={valid_loss:.4f}"
                )
                if valid_loss < best_loss:
                    best_loss = valid_loss
                    best_state = copy.deepcopy(model.state_dict())
                    torch.save(model.state_dict(), checkpoint_path)
                    patience_counter = 0
                else:
                    patience_counter += 1
            else:
                valid_loss = ""
                print(f"Pretrain {epoch}/{self.config.pretrain_epochs}: train_loss={train_loss:.4f}")
            history.append({"epoch": epoch, "train_loss": train_loss, "valid_loss": valid_loss})
            if should_evaluate and patience_counter >= self.config.pretrain_patience:
                print(f"Pretraining stopped early after {self.config.pretrain_patience} validation checks without improvement.")
                break
        model.load_state_dict(best_state)
        write_csv(self.output_dir / "pretrain_history.csv", history, ["epoch", "train_loss", "valid_loss"])
        return model

    def evaluate_pretrain(self, model, data_loader):
        model.eval()
        criterion = nn.MSELoss(reduction="mean")
        predictions = []
        targets = []
        with torch.no_grad():
            for inputs, _ in data_loader:
                inputs = inputs.to(self.device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=self.use_amp):
                    output = model(inputs)
                predictions.append(output["pred_temporal"])
                targets.append(output["target_temporal"])
        return criterion(torch.cat(predictions, dim=0), torch.cat(targets, dim=0)).item()

    def load_pretrained_backbone(self, model, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        target_state = model.state_dict()
        compatible = {
            key: value
            for key, value in checkpoint.items()
            if key in target_state and value.shape == target_state[key].shape
        }
        message = model.load_state_dict(compatible, strict=False)
        print(f"Loaded pretraining checkpoint: {checkpoint_path}")
        print(message)
        nn.init.trunc_normal_(model.head.weight, std=2e-5)
        if model.head.bias is not None:
            nn.init.constant_(model.head.bias, 0)
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model.head.parameters():
            parameter.requires_grad = True

    def finetune(self, model, train_loader, valid_loader, test_loader, pretrained_path, checkpoint_path):
        model = model.to(self.device)
        self.load_pretrained_backbone(model, pretrained_path)
        optimizer = torch.optim.Adam(
            model.head.parameters(),
            lr=self.config.finetune_lr,
            weight_decay=self.config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.config.finetune_epochs,
            eta_min=self.config.min_lr,
        )
        scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)
        criterion = nn.CrossEntropyLoss()
        best_f1 = -1.0
        best_epoch = 0
        best_state = copy.deepcopy(model.state_dict())
        patience_counter = 0
        history = []
        mild_max = min(max(1, int(self.config.node_num * 0.5)), self.config.node_num - 1)
        severe_min = min(mild_max + 1, self.config.node_num - 1)
        severe_max = self.config.node_num - 1
        for epoch in range(1, self.config.finetune_epochs + 1):
            self.set_frozen_training_mode(model)
            loss_sum = 0.0
            for inputs, labels in train_loader:
                inputs = inputs.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                mild_inputs = balanced_device_mask(inputs, self.config.node_num, 1, mild_max)
                severe_inputs = balanced_device_mask(inputs, self.config.node_num, severe_min, severe_max)
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=self.use_amp):
                    logits = model(torch.cat([inputs, mild_inputs, severe_inputs], dim=0))
                    clean_logits, mild_logits, severe_logits = logits.chunk(3, dim=0)
                    loss = (
                        criterion(clean_logits, labels)
                        + self.config.mild_loss_weight * criterion(mild_logits, labels)
                        + self.config.severe_loss_weight * criterion(severe_logits, labels)
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.head.parameters(), self.config.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                loss_sum += loss.item()
            scheduler.step()
            train_loss = loss_sum / len(train_loader)
            valid_loss, valid_accuracy, valid_f1 = self.evaluate_classifier(model, valid_loader)
            learning_rate = optimizer.param_groups[0]["lr"]
            print(
                f"Finetune {epoch}/{self.config.finetune_epochs} [lr={learning_rate:.6f}]: "
                f"train_loss={train_loss:.4f}, valid_loss={valid_loss:.4f}, "
                f"valid_acc={valid_accuracy * 100:.2f}, valid_f1={valid_f1 * 100:.2f}"
            )
            history.append(
                {
                    "epoch": epoch,
                    "learning_rate": learning_rate,
                    "train_loss": train_loss,
                    "valid_loss": valid_loss,
                    "valid_accuracy": valid_accuracy,
                    "valid_macro_f1": valid_f1,
                }
            )
            if valid_f1 > best_f1:
                best_f1 = valid_f1
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                torch.save(model.state_dict(), checkpoint_path)
                patience_counter = 0
            else:
                patience_counter += 1
            if patience_counter >= self.config.finetune_patience:
                print(f"Fine-tuning stopped early after {self.config.finetune_patience} epochs without improvement.")
                break
        model.load_state_dict(best_state)
        write_csv(
            self.output_dir / "finetune_history.csv",
            history,
            ["epoch", "learning_rate", "train_loss", "valid_loss", "valid_accuracy", "valid_macro_f1"],
        )
        train_metrics = self.evaluate_classifier(model, train_loader)
        valid_metrics = self.evaluate_classifier(model, valid_loader)
        test_metrics = self.evaluate_classifier(model, test_loader)
        print("=" * 72)
        print(f"Best validation epoch: {best_epoch}")
        self.print_split_metrics("Train", train_metrics)
        self.print_split_metrics("Valid", valid_metrics)
        self.print_split_metrics("Test", test_metrics)
        print("=" * 72)
        return model, {
            "best_epoch": best_epoch,
            "train": train_metrics,
            "valid": valid_metrics,
            "test": test_metrics,
        }

    def evaluate_classifier(self, model, data_loader):
        model.eval()
        criterion = nn.CrossEntropyLoss()
        logits_all = []
        labels_all = []
        loss_sum = 0.0
        with torch.no_grad():
            for inputs, labels in data_loader:
                inputs = inputs.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=self.use_amp):
                    logits = model(inputs)
                    loss = criterion(logits, labels)
                loss_sum += loss.item()
                logits_all.append(logits.cpu())
                labels_all.append(labels.cpu())
        logits = torch.cat(logits_all, dim=0).numpy()
        labels = torch.cat(labels_all, dim=0).numpy()
        accuracy, macro_f1 = calculate_metrics(labels, logits)
        return loss_sum / len(data_loader), accuracy, macro_f1

    def evaluate_missing_combinations(self, model, test_loader):
        model.eval()
        devices = list(range(self.config.node_num))
        detailed_rows = []
        summary_rows = []
        print("=" * 72)
        print("Missing-device evaluation")
        print("=" * 72)
        for available_count in range(self.config.node_num, 0, -1):
            combinations = list(itertools.combinations(devices, available_count))
            accuracies = []
            macro_f1_scores = []
            for kept_devices in combinations:
                dropped_devices = tuple(sorted(set(devices) - set(kept_devices)))
                logits_all = []
                labels_all = []
                with torch.no_grad():
                    for inputs, labels in test_loader:
                        inputs = inputs.to(self.device, non_blocking=True)
                        masked_inputs = fixed_device_mask(inputs, self.config.node_num, dropped_devices)
                        with torch.cuda.amp.autocast(enabled=self.use_amp):
                            logits = model(masked_inputs)
                        logits_all.append(logits.cpu())
                        labels_all.append(labels)
                logits = torch.cat(logits_all, dim=0).numpy()
                labels = torch.cat(labels_all, dim=0).numpy()
                accuracy, macro_f1 = calculate_metrics(labels, logits)
                accuracies.append(accuracy)
                macro_f1_scores.append(macro_f1)
                detailed_rows.append(
                    {
                        "available_count": available_count,
                        "total_devices": self.config.node_num,
                        "kept_devices": "|".join(f"D{value}" for value in kept_devices),
                        "dropped_devices": "|".join(f"D{value}" for value in dropped_devices),
                        "accuracy": accuracy,
                        "macro_f1": macro_f1,
                    }
                )
            mean_accuracy = float(np.mean(accuracies))
            mean_macro_f1 = float(np.mean(macro_f1_scores))
            summary_rows.append(
                {
                    "available_count": available_count,
                    "total_devices": self.config.node_num,
                    "combination_count": len(combinations),
                    "mean_accuracy": mean_accuracy,
                    "mean_macro_f1": mean_macro_f1,
                }
            )
            print(
                f"Available {available_count}/{self.config.node_num} | combinations {len(combinations):3d} | "
                f"Acc {mean_accuracy * 100:6.2f}% | Macro F1 {mean_macro_f1 * 100:6.2f}%"
            )
        print("=" * 72)
        write_csv(
            self.output_dir / "missing_device_combinations_opp.csv",
            detailed_rows,
            ["available_count", "total_devices", "kept_devices", "dropped_devices", "accuracy", "macro_f1"],
        )
        write_csv(
            self.output_dir / "missing_device_summary_opp.csv",
            summary_rows,
            ["available_count", "total_devices", "combination_count", "mean_accuracy", "mean_macro_f1"],
        )
        return detailed_rows, summary_rows

    @staticmethod
    def set_frozen_training_mode(model):
        model.train()
        for name, module in model.named_modules():
            if name == "" or name.startswith("head"):
                continue
            module.eval()
        model.head.train()

    @staticmethod
    def print_split_metrics(name, metrics):
        loss, accuracy, macro_f1 = metrics
        print(f"{name:5s} Loss {loss:.4f} | Acc {accuracy * 100:.2f}% | Macro F1 {macro_f1 * 100:.2f}%")

