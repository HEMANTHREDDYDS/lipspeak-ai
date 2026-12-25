
import argparse
import json
import random
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch

from tqdm import tqdm

from lipspeak.model import LipSpeakNet, count_parameters
from lipspeak.dataloader import create_dataloaders
from lipspeak.loss import LipSpeakCTCLoss
from lipspeak.decoder import (
    GreedyCTCDecoder,
    calculate_metrics
)


# ==========================================
# REPRODUCIBILITY
# ==========================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==========================================
# DEVICE SELECTION
# ==========================================

def select_device(name="auto"):

    if name != "auto":
        return torch.device(name)

    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


# ==========================================
# TRAINING LOOP
# ==========================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    decoder,
    device,
    accumulation_steps,
    gradient_clip
):

    model.train()

    total_loss = 0.0
    total_samples = 0

    references = []
    predictions = []

    optimizer.zero_grad(set_to_none=True)

    progress = tqdm(
        loader,
        desc="Training",
        leave=False
    )

    total_batches = len(loader)

    for step, batch in enumerate(progress):

        videos = batch["videos"].to(device)

        logits = model(videos)

        loss = criterion(
            logits,
            batch["targets"],
            batch["input_lengths"],
            batch["target_lengths"]
        )

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                f"Non-finite loss at batch {step}"
            )

        group_start = (
            step // accumulation_steps
        ) * accumulation_steps

        group_end = min(
            group_start + accumulation_steps,
            total_batches
        )

        group_samples = sum(
            min(
                loader.batch_size,
                len(loader.dataset)
                - i * loader.batch_size
            )
            for i in range(group_start, group_end)
        )

        batch_size = videos.shape[0]

        scaled_loss = loss * (
            batch_size / group_samples
        )

        scaled_loss.backward()

        if step + 1 == group_end:

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=gradient_clip,
                error_if_nonfinite=True
            )

            optimizer.step()

            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

        predictions.extend(
            decoder.decode(logits.detach())
        )

        references.extend(
            batch["transcripts"]
        )

        progress.set_postfix(
            loss=f"{total_loss / total_samples:.4f}"
        )

    metrics = calculate_metrics(
        references,
        predictions
    )

    return {
        "loss": total_loss / total_samples,
        **metrics
    }


# ==========================================
# VALIDATION LOOP
# ==========================================

@torch.no_grad()
def validate(
    model,
    loader,
    criterion,
    decoder,
    device
):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    references = []
    predictions = []

    progress = tqdm(
        loader,
        desc="Validation",
        leave=False
    )

    for batch in progress:

        videos = batch["videos"].to(device)

        logits = model(videos)

        loss = criterion(
            logits,
            batch["targets"],
            batch["input_lengths"],
            batch["target_lengths"]
        )

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                "Non-finite validation loss"
            )

        batch_size = videos.shape[0]

        total_loss += loss.item() * batch_size
        total_samples += batch_size

        predictions.extend(
            decoder.decode(logits)
        )

        references.extend(
            batch["transcripts"]
        )

    metrics = calculate_metrics(
        references,
        predictions
    )

    return {
        "loss": total_loss / total_samples,
        **metrics
    }


# ==========================================
# CHECKPOINT SAVING
# ==========================================

def save_checkpoint(state, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = path.with_suffix(".tmp")

    torch.save(state, temporary)

    temporary.replace(path)


# ==========================================
# MAIN TRAINING PIPELINE
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/training.json"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None
    )

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    args = parser.parse_args()

    with open(args.config) as file:
        config = json.load(file)

    model_config = config["model"]
    train_config = config["training"]

    if args.epochs is not None:
        train_config["epochs"] = args.epochs

    if train_config["epochs"] < 1:
        raise ValueError("Epochs must be positive")

    set_seed(config["seed"])

    device = select_device(
        train_config["device"]
    )

    print("Training device:", device)

    checkpoint_dir = Path(
        config["paths"]["checkpoint_dir"]
    )

    report_dir = Path(
        config["paths"]["report_dir"]
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Initialize model

    model = LipSpeakNet(
        vocab_size=model_config["vocab_size"],
        cnn_channels=model_config["cnn_channels"],
        feature_dim=model_config["feature_dim"],
        lstm_hidden_size=model_config[
            "lstm_hidden_size"
        ],
        lstm_layers=model_config["lstm_layers"],
        dropout=model_config["dropout"]
    ).to(device)

    print("\nModel parameters:")
    print(count_parameters(model))

    # Load datasets

    train_loader, val_loader, _ = (
        create_dataloaders(
            batch_size=train_config["batch_size"],
            num_workers=train_config["num_workers"],
            seed=config["seed"]
        )
    )

    # Loss function

    criterion = LipSpeakCTCLoss(
        blank_id=train_config["blank_id"],
        ctc_device=train_config["ctc_device"]
    )

    decoder = GreedyCTCDecoder()

    # Optimizer

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config["learning_rate"],
        weight_decay=train_config["weight_decay"]
    )

    # Learning rate scheduler

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=3,
            min_lr=1e-6
        )
    )

    start_epoch = 1
    best_cer = float("inf")
    best_epoch = 0
    patience_counter = 0
    history = []

    last_path = checkpoint_dir / "last_model.pt"
    best_path = checkpoint_dir / "best_model.pt"

    mlflow_run_id = None

    # Resume interrupted training

    if args.resume:

        if not last_path.exists():
            raise FileNotFoundError(last_path)

        # Only load your own trusted checkpoint
        checkpoint = torch.load(
            last_path,
            map_location="cpu",
            weights_only=False
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

        start_epoch = checkpoint["epoch"] + 1
        best_cer = checkpoint["best_cer"]
        best_epoch = checkpoint["best_epoch"]

        patience_counter = checkpoint[
            "patience_counter"
        ]

        history = checkpoint["history"]

        mlflow_run_id = checkpoint.get(
            "mlflow_run_id"
        )

        print("Resuming from epoch:", start_epoch)

    elif last_path.exists() or best_path.exists():

        raise RuntimeError(
            "Existing checkpoints found. "
            "Use --resume or back them up first."
        )

    if start_epoch > train_config["epochs"]:
        print("Requested epochs already completed.")
        return

    # MLflow experiment tracking

    mlflow.set_tracking_uri(
        "sqlite:///mlflow.db"
    )

    mlflow.set_experiment(
        "LipSpeak-AI"
    )

    run_options = (
        {"run_id": mlflow_run_id}
        if mlflow_run_id
        else {"run_name": "LipSpeakNet-Baseline"}
    )

    with mlflow.start_run(**run_options) as run:

        if not mlflow_run_id:

            mlflow.log_params({
                "model": model_config["name"],
                "device": str(device),
                "batch_size": train_config["batch_size"],
                "learning_rate": train_config[
                    "learning_rate"
                ],
                "weight_decay": train_config[
                    "weight_decay"
                ],
                "gradient_accumulation_steps":
                    train_config[
                        "gradient_accumulation_steps"
                    ],
                "dropout": model_config["dropout"],
                "vocab_size": model_config["vocab_size"],
                "training_samples": len(
                    train_loader.dataset
                ),
                "validation_samples": len(
                    val_loader.dataset
                ),
                **count_parameters(model)
            })

        mlflow.log_dict(
            config,
            "training_config.json"
        )

        print("\n========== TRAINING STARTED ==========")

        for epoch in range(
            start_epoch,
            train_config["epochs"] + 1
        ):

            start_time = time.perf_counter()

            # Training

            train_metrics = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                decoder,
                device,
                train_config[
                    "gradient_accumulation_steps"
                ],
                train_config["gradient_clip"]
            )

            # Validation

            val_metrics = validate(
                model,
                val_loader,
                criterion,
                decoder,
                device
            )

            scheduler.step(
                val_metrics["cer"]
            )

            learning_rate = (
                optimizer.param_groups[0]["lr"]
            )

            elapsed = (
                time.perf_counter() - start_time
            )

            record = {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_wer": train_metrics["wer"],
                "train_cer": train_metrics["cer"],
                "train_accuracy": train_metrics[
                    "sentence_accuracy"
                ],
                "val_loss": val_metrics["loss"],
                "val_wer": val_metrics["wer"],
                "val_cer": val_metrics["cer"],
                "val_accuracy": val_metrics[
                    "sentence_accuracy"
                ],
                "learning_rate": learning_rate,
                "epoch_seconds": elapsed
            }

            history.append(record)

            mlflow.log_metrics(
                {
                    key: value
                    for key, value in record.items()
                    if key != "epoch"
                },
                step=epoch
            )

            # Best model selection

            improved = val_metrics["cer"] < best_cer

            if improved:

                best_cer = val_metrics["cer"]
                best_epoch = epoch
                patience_counter = 0

            else:

                patience_counter += 1

            # Save checkpoints

            state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict":
                    optimizer.state_dict(),
                "scheduler_state_dict":
                    scheduler.state_dict(),
                "best_cer": best_cer,
                "best_epoch": best_epoch,
                "patience_counter": patience_counter,
                "history": history,
                "config": config,
                "mlflow_run_id": run.info.run_id
            }

            if improved:

                save_checkpoint(state, best_path)

                print("Best model saved!")

            save_checkpoint(state, last_path)

            # Save training history

            pd.DataFrame(history).to_csv(
                report_dir / "training_history.csv",
                index=False
            )

            summary = {
                "epochs_completed": epoch,
                "best_epoch": best_epoch,
                "best_validation_cer": best_cer,
                "latest_metrics": record,
                "device": str(device),
                "mlflow_run_id": run.info.run_id
            }

            with open(
                report_dir / "training_summary.json",
                "w"
            ) as file:

                json.dump(
                    summary,
                    file,
                    indent=4
                )

            # Print epoch results

            print(
                f"\nEpoch {epoch:03d}/"
                f"{train_config['epochs']}"
            )

            print(
                f"Train Loss: "
                f"{train_metrics['loss']:.4f} | "
                f"Val Loss: "
                f"{val_metrics['loss']:.4f}"
            )

            print(
                f"Train CER: "
                f"{train_metrics['cer']:.2%} | "
                f"Val CER: "
                f"{val_metrics['cer']:.2%}"
            )

            print(
                f"Val WER: "
                f"{val_metrics['wer']:.2%} | "
                f"Val Accuracy: "
                f"{val_metrics['sentence_accuracy']:.2%}"
            )

            print(
                f"LR: {learning_rate:.8f} | "
                f"Time: {elapsed / 60:.2f} min"
            )

            print(
                f"Early stopping: "
                f"{patience_counter}/"
                f"{train_config['early_stopping_patience']}"
            )

            # Early stopping

            if patience_counter >= train_config[
                "early_stopping_patience"
            ]:

                print("\nEarly stopping triggered.")
                break

        # Log final artifacts

        mlflow.log_metric(
            "best_validation_cer",
            best_cer
        )

        mlflow.log_metric(
            "best_epoch",
            best_epoch
        )

        mlflow.log_artifacts(
            str(report_dir),
            artifact_path="training_reports"
        )

        if best_path.exists():

            mlflow.log_artifact(
                str(best_path),
                artifact_path="checkpoints"
            )

    print("\n========== TRAINING COMPLETED ==========")

    print("Best epoch:", best_epoch)

    print("Best validation CER:", best_cer)

    print("Best checkpoint:", best_path)


if __name__ == "__main__":
    main()
