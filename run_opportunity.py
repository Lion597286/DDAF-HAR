import argparse
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch

from config import ExperimentConfig
from configuration import load_config
from data import load_test_split, load_training_split
from randomness import seed_all
from torch.utils.data import DataLoader, TensorDataset
from trainer import ExperimentTrainer, get_device


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/opp/opp_30_60"),
                        help="Directory containing sub_<index>_data.npy and sub_<index>_label.npy")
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


def opportunity_loaders(config, data_dir, smoke_test=False):
    cfg = load_config("opp", config.seed, data_dir)
    cfg["subject_dir"] = data_dir
    cfg["test_user"] = list(config.test_users)
    cfg["dataset_cfg"]["user_label_size"] = config.user_count
    train, valid = load_training_split(cfg)
    test = load_test_split(cfg)

    def make_loader(split, limit, shuffle=False):
        inputs, labels = split
        if smoke_test:
            inputs, labels = inputs[:limit], labels[:limit]
        return DataLoader(
            TensorDataset(inputs, labels), batch_size=config.batch_size,
            shuffle=shuffle, num_workers=config.num_workers, pin_memory=torch.cuda.is_available(),
        )

    return make_loader(train, 128, shuffle=True), make_loader(valid, 64), make_loader(test, 64)


def main():
    cli = parse_args()
    from model import build_classification_model, build_pretrain_model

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
    seed_all(config.seed)
    data_dir = cli.data_dir.expanduser().resolve()
    train_loader, valid_loader, test_loader = opportunity_loaders(config, data_dir, cli.smoke_test)
    output_dir = create_output_dir(cli.output_dir)
    device = get_device(cli.gpu)
    trainer = ExperimentTrainer(config, device, output_dir)
    print(f"Device: {device}")
    print(f"Data: {data_dir}")
    print(f"Output: {output_dir}")
    print(
        f"Samples: train={len(train_loader.dataset)}, valid={len(valid_loader.dataset)}, "
        f"test={len(test_loader.dataset)}"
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

