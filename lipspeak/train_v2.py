
import argparse
import copy
import json
import random
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch

from tqdm import tqdm

from lipspeak.model import LipSpeakNet
from lipspeak.model import count_parameters

from lipspeak.loss import LipSpeakCTCLoss

from lipspeak.decoder import (
    GreedyCTCDecoder,
    calculate_metrics
)

from lipspeak.dataloader_v2 import (
    create_dataloaders_v2
)


# ==========================================
# RANDOM SEED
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


def synchronize(device):

    if device.type == "mps":

        torch.mps.synchronize()

    elif device.type == "cuda":

        torch.cuda.synchronize()


# ==========================================
# DATASET VERIFICATION
# ==========================================

def verify_dataset():

    split_dir = Path(
        "data/processed/v2/splits"
    )

    with open(
        split_dir / "split_summary.json"
    ) as file:

        split = json.load(file)

    with open(
        split_dir / "encoding_summary.json"
    ) as file:

        encoding = json.load(file)

    if not split["split_passed"]:

        raise RuntimeError(
            "Dataset splitting failed."
        )

    if split["speaker_leakage"]:

        raise RuntimeError(
            "Speaker leakage detected."
        )

    if split["sample_leakage"]:

        raise RuntimeError(
            "Sample leakage detected."
        )

    if not split["v1_validation_consistent"]:

        raise RuntimeError(
            "Validation benchmark changed."
        )

    if not split["v1_test_consistent"]:

        raise RuntimeError(
            "Test benchmark changed."
        )

    if not encoding["encoding_passed"]:

        raise RuntimeError(
            "CTC encoding failed."
        )

    if encoding["total_encoded_samples"] != 21980:

        raise RuntimeError(
            "Unexpected dataset size."
        )

    print("Dataset integrity: PASSED")


# ==========================================
# TRAINING EPOCH
# ==========================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    decoder,
    device,
    accumulation_steps,
    gradient_clip,
    epoch
):

    model.train()

    optimizer.zero_grad(
        set_to_none=True
    )

    total_loss = 0.0

    total_samples = 0

    references = []

    predictions = []

    total_batches = len(loader)

    progress = tqdm(
        loader,
        desc=f"Epoch {epoch} | Training",
        leave=False
    )

    for step, batch in enumerate(progress):

        videos = batch["videos"].to(device)

        batch_size = videos.shape[0]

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

        # Account for the final partial batch
        # when using gradient accumulation.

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

            for i in range(
                group_start,
                group_end
            )
        )

        scaled_loss = loss * (
            batch_size / group_samples
        )

        scaled_loss.backward()

        if (

            (step + 1) % accumulation_steps == 0

            or step + 1 == total_batches

        ):

            torch.nn.utils.clip_grad_norm_(

                model.parameters(),

                max_norm=gradient_clip,

                error_if_nonfinite=True
            )

            optimizer.step()

            optimizer.zero_grad(
                set_to_none=True
            )

        batch_loss = loss.item()

        total_loss += (
            batch_loss * batch_size
        )

        total_samples += batch_size

        batch_predictions = decoder.decode(
            logits.detach()
        )

        predictions.extend(
            batch_predictions
        )

        references.extend(
            batch["transcripts"]
        )

        progress.set_postfix({

            "loss": f"{total_loss / total_samples:.4f}",

            "samples": total_samples

        })

    metrics = calculate_metrics(

        references,

        predictions
    )

    metrics["loss"] = (
        total_loss / total_samples
    )

    return metrics


# ==========================================
# VALIDATION EPOCH
# ==========================================

@torch.no_grad()
def validate(
    model,
    loader,
    criterion,
    decoder,
    device,
    epoch
):

    model.eval()

    total_loss = 0.0

    total_samples = 0

    references = []

    predictions = []

    progress = tqdm(

        loader,

        desc=f"Epoch {epoch} | Validation",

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
                "Non-finite validation loss."
            )

        batch_size = videos.shape[0]

        total_loss += (
            loss.item() * batch_size
        )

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

    metrics["loss"] = (
        total_loss / total_samples
    )

    return metrics


# ==========================================
# ATOMIC CHECKPOINT SAVING
# ==========================================

def save_checkpoint(state, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = path.with_suffix(
        ".tmp"
    )

    torch.save(
        state,
        temporary_path
    )

    temporary_path.replace(path)


# ==========================================
# RANDOM STATE CHECKPOINTING
# ==========================================

def capture_rng_state(loader, device):

    state = {

        "python": random.getstate(),

        "numpy": np.random.get_state(),

        "torch": torch.get_rng_state(),

        "loader_generator":
            loader.generator.get_state()

    }

    if device.type == "mps":

        state["mps"] = torch.mps.get_rng_state()

    elif device.type == "cuda":

        state["cuda"] = (
            torch.cuda.get_rng_state_all()
        )

    return state


def restore_rng_state(
    state,
    loader,
    device
):

    random.setstate(
        state["python"]
    )

    np.random.set_state(
        state["numpy"]
    )

    torch.set_rng_state(
        state["torch"]
    )

    loader.generator.set_state(
        state["loader_generator"]
    )

    if (
        device.type == "mps"
        and "mps" in state
    ):

        torch.mps.set_rng_state(
            state["mps"]
        )

    elif (
        device.type == "cuda"
        and "cuda" in state
    ):

        torch.cuda.set_rng_state_all(
            state["cuda"]
        )


# ==========================================
# VERIFY RESUME CONFIGURATION
# ==========================================

def verify_resume_config(
    previous_config,
    current_config
):

    previous = copy.deepcopy(
        previous_config
    )

    current = copy.deepcopy(
        current_config
    )

    # Allow extending the epoch budget.

    previous["training"].pop(
        "epochs", None
    )

    current["training"].pop(
        "epochs", None
    )

    if previous != current:

        raise RuntimeError(

            "Configuration changed since checkpoint. "

            "Create a separate experiment instead "

            "of resuming with different settings."

        )


# ==========================================
# SAVE TRAINING REPORTS
# ==========================================

def save_reports(
    history,
    report_dir,
    best_epoch,
    best_cer,
    device,
    run_id,
    stopped_early
):

    history_df = pd.DataFrame(
        history
    )

    history_df.to_csv(

        report_dir / "training_history.csv",

        index=False
    )

    summary = {

        "dataset_version": "v2",

        "epochs_completed":
            history[-1]["epoch"],

        "best_epoch": best_epoch,

        "best_validation_cer": best_cer,

        "latest_metrics": history[-1],

        "device": str(device),

        "mlflow_run_id": run_id,

        "stopped_early": stopped_early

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

    return summary


# ==========================================
# MAIN TRAINING PIPELINE
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--config",

        default="configs/v2/training.json"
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

    training_config = config["training"]

    model_config = config["model"]

    data_config = config["data"]

    scheduler_config = config["scheduler"]

    paths = config["paths"]

    if args.epochs is not None:

        training_config["epochs"] = args.epochs

    epochs = training_config["epochs"]

    if epochs <= 0:

        raise ValueError(
            "Epoch count must be positive."
        )

    if training_config[
        "gradient_accumulation_steps"
    ] <= 0:

        raise ValueError(
            "Invalid gradient accumulation."
        )

    verify_dataset()

    set_seed(config["seed"])

    device = select_device(
        training_config["device"]
    )

    checkpoint_dir = Path(
        paths["checkpoint_dir"]
    )

    report_dir = Path(
        paths["report_dir"]
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    best_checkpoint = (
        checkpoint_dir / "best_model.pt"
    )

    last_checkpoint = (
        checkpoint_dir / "last_model.pt"
    )

    if not args.resume and (

        best_checkpoint.exists()

        or last_checkpoint.exists()

    ):

        raise RuntimeError(

            "Existing checkpoints detected. "

            "Use --resume or a new experiment directory."

        )

    # ======================================
    # CREATE DATALOADERS
    # ======================================

    train_loader, validation_loader, _ = (
        create_dataloaders_v2(

            batch_size=training_config[
                "batch_size"
            ],

            num_workers=training_config[
                "num_workers"
            ],

            augmentation=data_config[
                "augmentation"
            ],

            seed=config["seed"],

            paths={

                "train":
                    data_config["train_path"],

                "validation":
                    data_config["validation_path"],

                "test":
                    data_config["test_path"]

            },

            include_test=False
        )
    )

    if len(train_loader.dataset) != 19980:

        raise RuntimeError(
            "Incorrect V2 training dataset."
        )

    if len(validation_loader.dataset) != 1000:

        raise RuntimeError(
            "Incorrect validation dataset."
        )

    train_speakers = set(
        train_loader.dataset.df["speaker_id"]
    )

    validation_speakers = set(
        validation_loader.dataset.df["speaker_id"]
    )

    if (

        len(train_speakers) != 20

        or validation_speakers != {"s5"}

        or train_speakers & {"s5", "s6"}

    ):

        raise RuntimeError(
            "Incorrect speaker separation."
        )

    # ======================================
    # INITIALIZE MODEL
    # ======================================

    model = LipSpeakNet(

        vocab_size=model_config[
            "vocab_size"
        ],

        cnn_channels=model_config[
            "cnn_channels"
        ],

        feature_dim=model_config[
            "feature_dim"
        ],

        lstm_hidden_size=model_config[
            "lstm_hidden_size"
        ],

        lstm_layers=model_config[
            "lstm_layers"
        ],

        dropout=model_config[
            "dropout"
        ]

    ).to(device)

    parameter_counts = count_parameters(
        model
    )

    criterion = LipSpeakCTCLoss(

        blank_id=training_config[
            "blank_id"
        ],

        ctc_device=training_config[
            "ctc_device"
        ]
    )

    decoder = GreedyCTCDecoder()

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=training_config[
            "learning_rate"
        ],

        weight_decay=training_config[
            "weight_decay"
        ]
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(

            optimizer,

            mode="min",

            factor=scheduler_config[
                "factor"
            ],

            patience=scheduler_config[
                "patience"
            ],

            min_lr=scheduler_config[
                "min_lr"
            ]
        )
    )

    # ======================================
    # INITIAL TRAINING STATE
    # ======================================

    start_epoch = 1

    best_cer = float("inf")

    best_epoch = 0

    patience_counter = 0

    history = []

    previous_run_id = None

    stopped_early = False

    # ======================================
    # RESUME TRAINING
    # ======================================

    if args.resume:

        if not last_checkpoint.exists():

            raise FileNotFoundError(
                last_checkpoint
            )

        # Only load trusted local checkpoints.

        checkpoint = torch.load(

            last_checkpoint,

            map_location="cpu",

            weights_only=False
        )

        verify_resume_config(

            checkpoint["config"],

            config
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

        start_epoch = (
            checkpoint["epoch"] + 1
        )

        best_cer = checkpoint["best_cer"]

        best_epoch = checkpoint["best_epoch"]

        patience_counter = checkpoint[
            "patience_counter"
        ]

        history = checkpoint["history"]

        previous_run_id = checkpoint[
            "mlflow_run_id"
        ]

        restore_rng_state(

            checkpoint["rng_state"],

            train_loader,

            device
        )

        print(
            f"\nResuming from epoch {start_epoch}"
        )

        if patience_counter >= training_config[
            "early_stopping_patience"
        ]:

            print(
                "Training previously stopped early."
            )

            return

    if start_epoch > epochs:

        print(
            "Requested epochs already completed."
        )

        return

    # ======================================
    # TRAINING INFORMATION
    # ======================================

    print("\n====================================")

    print("LIPSPEAK AI V2 - MODEL TRAINING")

    print("====================================")

    print("Device:", device)

    print(
        "Parameters:",
        parameter_counts["trainable_parameters"]
    )

    print(
        "Training samples:",
        len(train_loader.dataset)
    )

    print(
        "Validation samples:",
        len(validation_loader.dataset)
    )

    print(
        "Training batches:",
        len(train_loader)
    )

    print(
        "Validation batches:",
        len(validation_loader)
    )

    print(
        "Batch size:",
        training_config["batch_size"]
    )

    print(
        "Workers:",
        training_config["num_workers"]
    )

    print(
        "Augmentation:",
        data_config["augmentation"]
    )

    print("Test dataset: NOT LOADED")

    print("Start epoch:", start_epoch)

    print("Target epoch:", epochs)

    # ======================================
    # MLFLOW CONFIGURATION
    # ======================================

    mlflow.set_tracking_uri(
        paths["tracking_uri"]
    )

    mlflow.set_experiment(
        config["experiment_name"]
    )

    run_options = (

        {"run_id": previous_run_id}

        if previous_run_id

        else {"run_name": config["run_name"]}
    )

    with mlflow.start_run(
        **run_options
    ) as run:

        run_id = run.info.run_id

        if not args.resume:

            mlflow.log_params({

                "dataset_version": "v2",

                "model": model_config["name"],

                "device": str(device),

                "training_samples":
                    len(train_loader.dataset),

                "validation_samples":
                    len(validation_loader.dataset),

                "training_speakers": 20,

                "validation_speaker": "s5",

                "batch_size":
                    training_config["batch_size"],

                "num_workers":
                    training_config["num_workers"],

                "learning_rate":
                    training_config["learning_rate"],

                "weight_decay":
                    training_config["weight_decay"],

                "gradient_accumulation_steps":
                    training_config[
                        "gradient_accumulation_steps"
                    ],

                "dropout":
                    model_config["dropout"],

                "augmentation":
                    data_config["augmentation"],

                "vocab_size":
                    model_config["vocab_size"],

                "trainable_parameters":
                    parameter_counts[
                        "trainable_parameters"
                    ],

                "seed": config["seed"],

                "initialization": "from_scratch"

            })

        mlflow.log_dict(

            config,

            "training_config.json"
        )

        mlflow.set_tag(
            "target_epochs",
            str(epochs)
        )

        # ==================================
        # TRAINING LOOP
        # ==================================

        for epoch in range(
            start_epoch,
            epochs + 1
        ):

            synchronize(device)

            epoch_start = time.perf_counter()

            learning_rate_used = optimizer.param_groups[
                0
            ]["lr"]

            print(
                f"\n========== EPOCH {epoch}/{epochs} =========="
            )

            train_metrics = train_one_epoch(

                model=model,

                loader=train_loader,

                criterion=criterion,

                optimizer=optimizer,

                decoder=decoder,

                device=device,

                accumulation_steps=training_config[
                    "gradient_accumulation_steps"
                ],

                gradient_clip=training_config[
                    "gradient_clip"
                ],

                epoch=epoch
            )

            validation_metrics = validate(

                model=model,

                loader=validation_loader,

                criterion=criterion,

                decoder=decoder,

                device=device,

                epoch=epoch
            )

            scheduler.step(
                validation_metrics["cer"]
            )

            next_learning_rate = (
                optimizer.param_groups[0]["lr"]
            )

            synchronize(device)

            epoch_seconds = (

                time.perf_counter()

                - epoch_start
            )

            # ==============================
            # COLLECT METRICS
            # ==============================

            record = {

                "epoch": epoch,

                "train_loss":
                    train_metrics["loss"],

                "train_wer":
                    train_metrics["wer"],

                "train_cer":
                    train_metrics["cer"],

                "train_accuracy":
                    train_metrics["sentence_accuracy"],

                "val_loss":
                    validation_metrics["loss"],

                "val_wer":
                    validation_metrics["wer"],

                "val_cer":
                    validation_metrics["cer"],

                "val_accuracy":
                    validation_metrics[
                        "sentence_accuracy"
                    ],

                "learning_rate":
                    learning_rate_used,

                "next_learning_rate":
                    next_learning_rate,

                "epoch_seconds":
                    epoch_seconds

            }

            history.append(record)

            # ==============================
            # BEST MODEL SELECTION
            # ==============================

            improved = (

                validation_metrics["cer"]

                < best_cer
            )

            if improved:

                best_cer = (
                    validation_metrics["cer"]
                )

                best_epoch = epoch

                patience_counter = 0

            else:

                patience_counter += 1

            stopped_early = (

                patience_counter

                >= training_config[
                    "early_stopping_patience"
                ]
            )

            # ==============================
            # CHECKPOINT STATE
            # ==============================

            state = {

                "epoch": epoch,

                "model_state_dict":
                    model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "scheduler_state_dict":
                    scheduler.state_dict(),

                "best_cer": best_cer,

                "best_epoch": best_epoch,

                "patience_counter":
                    patience_counter,

                "history": history,

                "config": config,

                "mlflow_run_id": run_id,

                "rng_state": capture_rng_state(
                    train_loader,
                    device
                )

            }

            if improved:

                save_checkpoint(

                    state,

                    best_checkpoint
                )

                print(
                    "New best model saved."
                )

            save_checkpoint(

                state,

                last_checkpoint
            )

            # ==============================
            # SAVE LOCAL REPORTS
            # ==============================

            summary = save_reports(

                history=history,

                report_dir=report_dir,

                best_epoch=best_epoch,

                best_cer=best_cer,

                device=device,

                run_id=run_id,

                stopped_early=stopped_early
            )

            # ==============================
            # LOG MLFLOW METRICS
            # ==============================

            mlflow.log_metrics(

                {

                    key: float(value)

                    for key, value in record.items()

                    if key != "epoch"

                },

                step=epoch
            )

            mlflow.log_metrics({

                "best_validation_cer":
                    best_cer,

                "best_epoch":
                    float(best_epoch),

                "early_stopping_counter":
                    float(patience_counter)

            }, step=epoch)

            # ==============================
            # PRINT EPOCH RESULTS
            # ==============================

            print(
                f"Train Loss: {record['train_loss']:.4f}"
            )

            print(
                f"Validation Loss: {record['val_loss']:.4f}"
            )

            print(
                f"Train WER: {record['train_wer']:.2%}"
            )

            print(
                f"Train CER: {record['train_cer']:.2%}"
            )

            print(
                f"Validation WER: {record['val_wer']:.2%}"
            )

            print(
                f"Validation CER: {record['val_cer']:.2%}"
            )

            print(
                f"Validation Accuracy: {record['val_accuracy']:.2%}"
            )

            print(
                f"Best CER: {best_cer:.2%}"
            )

            print(
                f"Best Epoch: {best_epoch}"
            )

            print(
                f"Learning Rate: {learning_rate_used:.8f}"
            )

            print(
                f"Next Learning Rate: {next_learning_rate:.8f}"
            )

            print(
                f"Epoch Time: {epoch_seconds / 60:.2f} minutes"
            )

            print(

                "Early stopping counter: "

                f"{patience_counter}/"

                f"{training_config['early_stopping_patience']}"

            )

            if stopped_early:

                print(
                    "\nEarly stopping triggered."
                )

                break

        # ==================================
        # FINAL MLFLOW ARTIFACTS
        # ==================================

        mlflow.log_artifacts(

            str(report_dir),

            artifact_path="training_reports"
        )

        mlflow.log_artifact(

            str(best_checkpoint),

            artifact_path="checkpoints"
        )

        mlflow.log_artifact(

            paths["tokenizer_path"],

            artifact_path="tokenizer"
        )

        mlflow.set_tag(

            "training_status",

            "early_stopped"

            if stopped_early

            else "epoch_budget_completed"
        )

        print("\n====================================")

        print("TRAINING SESSION COMPLETED")

        print("====================================")

        print(
            json.dumps(summary, indent=4)
        )

        print(
            "\nBest checkpoint:",
            best_checkpoint
        )

        print(
            "Last checkpoint:",
            last_checkpoint
        )

        print(
            "MLflow run ID:",
            run_id
        )


if __name__ == "__main__":

    main()
