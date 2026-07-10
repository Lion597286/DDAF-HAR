import argparse
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch

from config import ExperimentConfig
from data import build_loader, load_opportunity, resolve_data_dir, set_seed
from model import build_classification_model, build_pretrain_model
from trainer import ExperimentTrainer, get_device


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--gpu", type=str, default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--pretrain-epochs", type=int, default=100)
    parser.add_argument("--finetune-epochs", type=int, default=500)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--pretrained-checkpoint", type=str, default=None)
    parser.add_argument("--classifier-checkpoint", type=str, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def resolve_checkpoint(path):
    checkpoint = Path(path).expanduser().resolve()
    if checkpoint.suffix != ".pt":
        checkpoint = checkpoint.with_suffix(".pt")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    return checkpoint


def create_output_dir(explicit_path=None):
    if explicit_path:
        output_dir = Path(explicit_path).expanduser().resolve()
    else:
        run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path(__file__).resolve().parent / "check" / "opp" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def limit_for_smoke_test(data):
    data["train_data"] = data["train_data"][:128]
    data["train_labels"] = data["train_labels"][:128]
    data["valid_data"] = data["valid_data"][:64]
    data["valid_labels"] = data["valid_labels"][:64]
    data["test_data"] = data["test_data"][:64]
    data["test_labels"] = data["test_labels"][:64]


def main():
    cli = parse_args()
    config = ExperimentConfig(
        seed=cli.seed,
        batch_size=cli.batch_size,
        num_workers=cli.num_workers,
        pretrain_epochs=cli.pretrain_epochs,
        finetune_epochs=cli.finetune_epochs,
        use_amp=cli.amp,
    )
    if cli.smoke_test:
        config.pretrain_epochs = 1
        config.finetune_epochs = 1
        config.pretrain_eval_interval = 1
        config.pretrain_patience = 1
        config.finetune_patience = 1
    set_seed(config.seed)
    data_dir = resolve_data_dir(cli.data_dir)
    output_dir = create_output_dir(cli.output_dir)
    data = load_opportunity(data_dir, config.test_users, config.user_count)
    if cli.smoke_test:
        limit_for_smoke_test(data)
    pin_memory = torch.cuda.is_available()
    train_loader = build_loader(
        data["train_data"],
        data["train_labels"],
        config.batch_size,
        True,
        config.num_workers,
        pin_memory,
    )
    valid_loader = build_loader(
        data["valid_data"],
        data["valid_labels"],
        config.batch_size,
        False,
        config.num_workers,
        pin_memory,
    )
    test_loader = build_loader(
        data["test_data"],
        data["test_labels"],
        config.batch_size,
        False,
        config.num_workers,
        pin_memory,
    )
    device = get_device(cli.gpu)
    trainer = ExperimentTrainer(config, device, output_dir)
    print(f"Device: {device}")
    print(f"Data: {data_dir}")
    print(f"Output: {output_dir}")
    print(
        f"Samples: train={len(data['train_data'])}, valid={len(data['valid_data'])}, "
        f"test={len(data['test_data'])}"
    )
    pretrain_checkpoint = output_dir / "pretrain_model.pt"
    classifier_checkpoint = output_dir / "finetune_model.pt"
    if cli.classifier_checkpoint:
        classifier_checkpoint = resolve_checkpoint(cli.classifier_checkpoint)
        classifier = build_classification_model(config).to(device)
        classifier.load_state_dict(torch.load(classifier_checkpoint, map_location=device))
        test_metrics = trainer.evaluate_classifier(classifier, test_loader)
        trainer.print_split_metrics("Test", test_metrics)
        trainer.evaluate_missing_combinations(classifier, test_loader)
        return
    if cli.pretrained_checkpoint:
        pretrain_checkpoint = resolve_checkpoint(cli.pretrained_checkpoint)
    else:
        pretrain_model = build_pretrain_model(config)
        trainer.pretrain(pretrain_model, train_loader, valid_loader, pretrain_checkpoint)
    classifier = build_classification_model(config)
    classifier, metrics = trainer.finetune(
        classifier,
        train_loader,
        valid_loader,
        test_loader,
        pretrain_checkpoint,
        classifier_checkpoint,
    )
    _, missing_summary = trainer.evaluate_missing_combinations(classifier, test_loader)
    result = {
        "dataset": "opp",
        "test_users": list(config.test_users),
        "data_dir": str(data_dir),
        "output_dir": str(output_dir),
        "config": asdict(config),
        "best_epoch": metrics["best_epoch"],
        "train": dict(zip(["loss", "accuracy", "macro_f1"], metrics["train"])),
        "valid": dict(zip(["loss", "accuracy", "macro_f1"], metrics["valid"])),
        "test": dict(zip(["loss", "accuracy", "macro_f1"], metrics["test"])),
        "missing_device_summary": missing_summary,
    }
    with (output_dir / "result.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()

