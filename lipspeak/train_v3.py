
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

from lipspeak.model_v3 import (
    LipSpeakNetV3,
    count_parameters
)

from lipspeak.dataloader_v3 import (
    create_dataloaders_v3
)

from lipspeak.loss_v3 import (
    LipSpeakMultiTaskLoss
)

from lipspeak.position_tokenizer import (
    GRIDPositionTokenizer
)

from lipspeak.decoder import (
    GreedyCTCDecoder,
    calculate_metrics
)


POSITION_NAMES = [
    "command",
    "colour",
    "preposition",
    "letter",
    "digit",
    "adverb"
]


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def select_device():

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


def verify_dataset():

    path = Path(
        "reports/v3/encoding/"
        "encoding_summary.json"
    )

    with open(path) as file:
        summary = json.load(file)

    assert summary["encoding_passed"]
    assert not summary["speaker_leakage"]
    assert not summary["test_dataset_loaded"]

    assert summary["splits"]["train"][
        "samples"
    ] == 19980

    assert summary["splits"]["validation"][
        "samples"
    ] == 1000

    assert summary["num_classes"] == [
        4, 4, 4, 25, 10, 4
    ]

    print("V3 dataset verification: PASSED")


def configure_stage(model, frozen):

    for parameter in model.backbone.parameters():

        parameter.requires_grad = not frozen

    model.train()

    if frozen:

        # Prevent BatchNorm running statistics
        # and backbone dropout from changing.

        model.backbone.eval()


def create_optimizer(model, config):

    training = config["training"]

    new_parameters = (

        list(
            model.temporal_attention.parameters()
        )

        + list(
            model.position_heads.parameters()
        )
    )

    return torch.optim.AdamW(

        [

            {
                "params":
                    model.backbone.parameters(),

                "lr":
                    training[
                        "backbone_learning_rate"
                    ]
            },

            {
                "params": new_parameters,

                "lr":
                    training[
                        "head_learning_rate"
                    ]
            }
        ],

        weight_decay=training["weight_decay"]
    )


def run_epoch(
    model,
    loader,
    criterion,
    optimizer,
    tokenizer,
    decoder,
    device,
    epoch,
    training,
    frozen=False,
    gradient_clip=5.0
):

    if training:

        configure_stage(
            model,
            frozen
        )

    else:

        model.eval()

    loss_sums = {

        "loss": 0.0,

        "ctc_loss": 0.0,

        "auxiliary_loss": 0.0
    }

    position_loss_sums = np.zeros(6)

    position_correct = torch.zeros(
        6,
        dtype=torch.long
    )

    sample_count = 0

    references = []
    ctc_predictions = []
    position_predictions = []

    description = (

        f"Epoch {epoch:02d} Train"

        if training

        else f"Epoch {epoch:02d} Validation"
    )

    progress = tqdm(

        loader,

        desc=description,

        leave=False
    )

    synchronize(device)

    start_time = time.perf_counter()

    with torch.set_grad_enabled(training):

        for batch in progress:

            speakers = set(
                batch["speaker_ids"]
            )

            if training:

                if {"s5", "s6"} & speakers:

                    raise RuntimeError(
                        "Training speaker leakage."
                    )

            else:

                if speakers != {"s5"}:

                    raise RuntimeError(
                        "Invalid validation speaker."
                    )

            videos = batch["videos"].to(
                device
            )

            position_targets = batch[
                "position_targets"
            ].to(device)

            if training:

                optimizer.zero_grad(
                    set_to_none=True
                )

            outputs = model(videos)

            losses = criterion(

                outputs,

                batch["targets"],

                batch["input_lengths"],

                batch["target_lengths"],

                position_targets
            )

            loss = losses["loss"]

            if not torch.isfinite(loss):

                raise RuntimeError(
                    "Non-finite loss detected."
                )

            if training:

                loss.backward()

                grad_norm = (
                    torch.nn.utils.clip_grad_norm_(

                        model.parameters(),

                        max_norm=gradient_clip
                    )
                )

                if not torch.isfinite(grad_norm):

                    raise RuntimeError(
                        "Non-finite gradients."
                    )

                optimizer.step()

            size = videos.shape[0]

            sample_count += size

            for key in loss_sums:

                loss_sums[key] += (

                    losses[key]
                    .detach().item()

                    * size
                )

            position_loss_sums += (

                losses["position_losses"]

                .detach().cpu().numpy()

                * size
            )

            predicted_positions = torch.stack(

                [

                    logits.detach().argmax(dim=-1)

                    for logits in outputs[
                        "position_logits"
                    ]
                ],

                dim=1
            )

            position_correct += (

                predicted_positions

                .eq(position_targets)

                .sum(dim=0)

                .cpu()
            )

            references.extend(
                batch["transcripts"]
            )

            ctc_predictions.extend(

                decoder.decode(

                    outputs["ctc_logits"]
                    .detach()
                )
            )

            position_predictions.extend([

                tokenizer.decode(labels)

                for labels in
                predicted_positions.cpu().tolist()
            ])

            progress.set_postfix({

                "loss": (
                    f"{loss_sums['loss'] / sample_count:.4f}"
                ),

                "aux": (
                    f"{loss_sums['auxiliary_loss'] / sample_count:.4f}"
                ),

                "pos_acc": (
                    f"{float(position_correct.sum()) / (sample_count * 6):.2%}"
                )
            })

    synchronize(device)

    elapsed = time.perf_counter() - start_time

    ctc_metrics = calculate_metrics(

        references,

        ctc_predictions
    )

    position_metrics = calculate_metrics(

        references,

        position_predictions
    )

    metrics = {

        key: value / sample_count

        for key, value in loss_sums.items()
    }

    metrics.update({

        "ctc_wer":
            ctc_metrics["wer"],

        "ctc_cer":
            ctc_metrics["cer"],

        "ctc_accuracy":
            ctc_metrics["sentence_accuracy"],

        "position_wer":
            position_metrics["wer"],

        "position_cer":
            position_metrics["cer"],

        "position_accuracy":
            position_metrics["sentence_accuracy"],

        "mean_position_accuracy":

            float(position_correct.sum())

            / (sample_count * 6),

        "seconds": elapsed,

        "samples_per_second":
            sample_count / max(elapsed, 1e-9)
    })

    for index, name in enumerate(
        POSITION_NAMES
    ):

        metrics[f"{name}_accuracy"] = (

            position_correct[index].item()

            / sample_count
        )

        metrics[f"{name}_loss"] = float(

            position_loss_sums[index]

            / sample_count
        )

    return metrics


def save_checkpoint(state, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = path.with_suffix(".tmp")

    torch.save(
        state,
        temporary
    )

    temporary.replace(path)


def capture_rng_state(loader, device):

    state = {

        "python": random.getstate(),

        "numpy": np.random.get_state(),

        "torch": torch.get_rng_state(),

        "loader": loader.generator.get_state()
    }

    if device.type == "mps":

        state["mps"] = torch.mps.get_rng_state()

    elif device.type == "cuda":

        state["cuda"] = torch.cuda.get_rng_state_all()

    return state


def restore_rng_state(state, loader, device):

    random.setstate(state["python"])

    np.random.set_state(state["numpy"])

    torch.set_rng_state(state["torch"])

    loader.generator.set_state(
        state["loader"]
    )

    if device.type == "mps" and "mps" in state:

        torch.mps.set_rng_state(state["mps"])

    elif device.type == "cuda" and "cuda" in state:

        torch.cuda.set_rng_state_all(state["cuda"])


def verify_resume_config(previous, current):

    previous = json.loads(
        json.dumps(previous)
    )

    current = json.loads(
        json.dumps(current)
    )

    previous["training"].pop("epochs", None)

    current["training"].pop("epochs", None)

    if previous != current:

        raise RuntimeError(

            "Resume configuration differs from "
            "the saved checkpoint. Only the total "
            "number of epochs may change."
        )


def save_reports(
    history,
    report_dir,
    best_ctc,
    best_ctc_epoch,
    best_position,
    best_position_epoch,
    best_joint,
    patience_counter,
    device,
    run_id,
    stopped_early
):

    pd.DataFrame(history).to_csv(

        report_dir / "training_history.csv",

        index=False
    )

    summary = {

        "model": "LipSpeakNetV3",

        "dataset_version": "v3",

        "epochs_completed": len(history),

        "best_ctc_cer": best_ctc,

        "best_ctc_epoch": best_ctc_epoch,

        "best_position_wer": best_position,

        "best_position_epoch":
            best_position_epoch,

        "best_finetuning_joint_score": (

            best_joint

            if np.isfinite(best_joint)

            else None
        ),

        "early_stopping_counter":
            patience_counter,

        "latest_metrics": history[-1],

        "device": str(device),

        "mlflow_run_id": run_id,

        "stopped_early": stopped_early,

        "test_dataset_loaded": False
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


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--config",

        default="configs/v3/training.json"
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

    if args.epochs is not None:

        config["training"]["epochs"] = args.epochs

    training = config["training"]

    paths = config["paths"]

    if training["epochs"] <= 0:

        raise ValueError(
            "Epoch count must be positive."
        )

    set_seed(config["seed"])

    verify_dataset()

    device = select_device()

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

    last_path = checkpoint_dir / "last_model.pt"

    best_ctc_path = (
        checkpoint_dir / "best_ctc_model.pt"
    )

    best_position_path = (
        checkpoint_dir / "best_position_model.pt"
    )

    best_joint_path = (
        checkpoint_dir / "best_joint_model.pt"
    )

    if not args.resume and any(

        path.exists()

        for path in [

            last_path,

            best_ctc_path,

            best_position_path,

            best_joint_path
        ]
    ):

        raise RuntimeError(

            "Existing V3 checkpoints detected. "
            "Use --resume or create a new experiment "
            "directory."
        )

    if args.resume and not last_path.exists():

        raise FileNotFoundError(last_path)

    train_loader, validation_loader = (

        create_dataloaders_v3(

            batch_size=training["batch_size"],

            num_workers=training["num_workers"],

            augmentation=training["augmentation"],

            seed=config["seed"]
        )
    )

    model = LipSpeakNetV3(
        **config["model"]
    )

    if not args.resume:

        model.load_pretrained_v2(
            paths["pretrained_checkpoint"]
        )

    model.to(device)

    criterion = LipSpeakMultiTaskLoss(

        **config["loss"],

        ctc_device=training["ctc_device"]

    ).to(device)

    optimizer = create_optimizer(

        model,

        config
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(

            optimizer,

            mode="min",

            **config["scheduler"]
        )
    )

    tokenizer = GRIDPositionTokenizer()

    decoder = GreedyCTCDecoder()

    start_epoch = 1

    best_ctc = float("inf")

    best_position = float("inf")

    best_joint = float("inf")

    best_ctc_epoch = 0

    best_position_epoch = 0

    patience_counter = 0

    history = []

    run_id = None

    if args.resume:

        checkpoint = torch.load(

            last_path,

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

        start_epoch = checkpoint["epoch"] + 1

        best_ctc = checkpoint["best_ctc"]

        best_position = checkpoint["best_position"]

        best_joint = checkpoint["best_joint"]

        best_ctc_epoch = checkpoint[
            "best_ctc_epoch"
        ]

        best_position_epoch = checkpoint[
            "best_position_epoch"
        ]

        patience_counter = checkpoint[
            "patience_counter"
        ]

        history = checkpoint["history"]

        run_id = checkpoint["mlflow_run_id"]

        restore_rng_state(

            checkpoint["rng_state"],

            train_loader,

            device
        )

        print(
            f"Resuming from epoch {start_epoch}"
        )

        if patience_counter >= training[
            "early_stopping_patience"
        ]:

            print(
                "Early stopping already reached."
            )

            return

    if start_epoch > training["epochs"]:

        print(
            "Requested epochs already completed."
        )

        return

    mlflow.set_tracking_uri(
        paths["tracking_uri"]
    )

    mlflow.set_experiment(
        config["experiment_name"]
    )

    print("\nLIPSPEAK V3 TRAINING")

    print("Device:", device)

    print("Parameters:", count_parameters(model))

    print("Start epoch:", start_epoch)

    print("Target epochs:", training["epochs"])

    print("Warm-up epochs:", training["warmup_epochs"])

    print("Test dataset: NOT LOADED")

    stopped_early = False

    with mlflow.start_run(

        run_id=run_id,

        run_name=(
            None

            if run_id

            else config["run_name"]
        )

    ) as run:

        run_id = run.info.run_id

        if not args.resume:

            mlflow.log_params({

                "dataset_version": "v3",

                "model": "LipSpeakNetV3",

                "pretrained_epoch": 32,

                "training_samples": 19980,

                "validation_samples": 1000,

                "batch_size":
                    training["batch_size"],

                "num_workers":
                    training["num_workers"],

                "warmup_epochs":
                    training["warmup_epochs"],

                "backbone_lr":
                    training["backbone_learning_rate"],

                "head_lr":
                    training["head_learning_rate"],

                "auxiliary_weight":
                    config["loss"]["auxiliary_weight"],

                "position_weights":

                    json.dumps(
                        config["loss"]["position_weights"]
                    ),

                "device": str(device),

                "parameters":

                    count_parameters(model)[
                        "total_parameters"
                    ]
            })

            mlflow.log_dict(

                config,

                "training_config.json"
            )

        mlflow.set_tag(

            "target_epochs",

            str(training["epochs"])
        )

        for epoch in range(

            start_epoch,

            training["epochs"] + 1
        ):

            frozen = epoch <= training[
                "warmup_epochs"
            ]

            stage = (

                "warmup"

                if frozen

                else "finetuning"
            )

            if epoch == training[
                "warmup_epochs"
            ] + 1:

                print("\nUNFREEZING BACKBONE")

            backbone_lr = optimizer.param_groups[0]["lr"]

            head_lr = optimizer.param_groups[1]["lr"]

            print(

                f"\nEpoch {epoch:02d} | "

                f"Stage: {stage} | "

                f"Backbone LR: "
                f"{0 if frozen else backbone_lr:.7f} | "

                f"Head LR: {head_lr:.7f}"
            )

            train_metrics = run_epoch(

                model,

                train_loader,

                criterion,

                optimizer,

                tokenizer,

                decoder,

                device,

                epoch,

                training=True,

                frozen=frozen,

                gradient_clip=training[
                    "gradient_clip"
                ]
            )

            val_metrics = run_epoch(

                model,

                validation_loader,

                criterion,

                optimizer,

                tokenizer,

                decoder,

                device,

                epoch,

                training=False
            )

            # Joint score is a provisional
            # training-selection criterion.
            # Final selection will use hybrid decoding.

            joint_score = (

                0.5 * val_metrics["ctc_wer"]

                + 0.5 * val_metrics["position_wer"]
            )

            improved_ctc = (

                val_metrics["ctc_cer"]

                < best_ctc
            )

            improved_position = (

                val_metrics["position_wer"]

                < best_position
            )

            if improved_ctc:

                best_ctc = val_metrics["ctc_cer"]

                best_ctc_epoch = epoch

            if improved_position:

                best_position = val_metrics[
                    "position_wer"
                ]

                best_position_epoch = epoch

            improved_joint = False

            if not frozen:

                scheduler.step(joint_score)

                if joint_score < best_joint:

                    best_joint = joint_score

                    patience_counter = 0

                    improved_joint = True

                else:

                    patience_counter += 1

            record = {

                "epoch": epoch,

                "stage": stage,

                "backbone_frozen": frozen,

                "backbone_lr":

                    0.0 if frozen else backbone_lr,

                "head_lr": head_lr,

                "next_backbone_lr":

                    optimizer.param_groups[0]["lr"],

                "next_head_lr":

                    optimizer.param_groups[1]["lr"],

                "val_joint_score": joint_score,

                "epoch_seconds":

                    train_metrics["seconds"]

                    + val_metrics["seconds"],

                **{

                    f"train_{key}": value

                    for key, value in
                    train_metrics.items()
                },

                **{

                    f"val_{key}": value

                    for key, value in
                    val_metrics.items()
                }
            }

            history.append(record)

            stopped_early = (

                not frozen

                and patience_counter >= training[
                    "early_stopping_patience"
                ]
            )

            state = {

                "epoch": epoch,

                "model_state_dict":
                    model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "scheduler_state_dict":
                    scheduler.state_dict(),

                "best_ctc": best_ctc,

                "best_ctc_epoch": best_ctc_epoch,

                "best_position": best_position,

                "best_position_epoch":
                    best_position_epoch,

                "best_joint": best_joint,

                "patience_counter":
                    patience_counter,

                "history": history,

                "config": config,

                "mlflow_run_id": run_id,

                "rng_state":

                    capture_rng_state(
                        train_loader,
                        device
                    )
            }

            if improved_ctc:

                save_checkpoint(
                    state,
                    best_ctc_path
                )

                print("New best CTC checkpoint.")

            if improved_position:

                save_checkpoint(
                    state,
                    best_position_path
                )

                print("New best position checkpoint.")

            if improved_joint:

                save_checkpoint(
                    state,
                    best_joint_path
                )

                print("New best joint checkpoint.")

            save_checkpoint(

                state,

                last_path
            )

            summary = save_reports(

                history,

                report_dir,

                best_ctc,

                best_ctc_epoch,

                best_position,

                best_position_epoch,

                best_joint,

                patience_counter,

                device,

                run_id,

                stopped_early
            )

            mlflow.log_metrics(

                {

                    key: float(value)

                    for key, value in record.items()

                    if isinstance(value, (int, float))

                    and not isinstance(value, bool)
                },

                step=epoch
            )

            print(

                f"\nEpoch {epoch:02d} completed | "

                f"Time: {record['epoch_seconds']:.1f}s"
            )

            print(

                f"Train loss: "
                f"{train_metrics['loss']:.4f} | "

                f"Val loss: "
                f"{val_metrics['loss']:.4f}"
            )

            print(

                f"CTC WER: "
                f"{val_metrics['ctc_wer']:.2%} | "

                f"CER: "
                f"{val_metrics['ctc_cer']:.2%} | "

                f"Sentence Acc: "
                f"{val_metrics['ctc_accuracy']:.2%}"
            )

            print(

                f"Position WER: "
                f"{val_metrics['position_wer']:.2%} | "

                f"CER: "
                f"{val_metrics['position_cer']:.2%} | "

                f"Sentence Acc: "
                f"{val_metrics['position_accuracy']:.2%}"
            )

            print("\nVALIDATION POSITION ACCURACY")

            for name in POSITION_NAMES:

                print(

                    f"{name:15s}: "

                    f"{val_metrics[f'{name}_accuracy']:.2%}"
                )

            print(

                "\nTraining throughput:",

                f"{train_metrics['samples_per_second']:.2f}",

                "videos/second"
            )

            print(

                "Early stopping:",

                f"{patience_counter}/"
                f"{training['early_stopping_patience']}"
            )

            print(
                "Checkpoint saved:", last_path
            )

            if stopped_early:

                print("\nEarly stopping triggered.")

                break

        mlflow.log_artifacts(

            str(report_dir),

            artifact_path="training_reports"
        )

        mlflow.log_artifact(

            paths["position_tokenizer"],

            artifact_path="tokenizers"
        )

        for path in [

            best_ctc_path,

            best_position_path,

            best_joint_path
        ]:

            if path.exists():

                mlflow.log_artifact(

                    str(path),

                    artifact_path="checkpoints"
                )

        print("\nV3 TRAINING SUMMARY\n")

        print(
            json.dumps(summary, indent=4)
        )

        print("\nTraining completed.")

        print("Reports:", report_dir)

        print("Checkpoints:", checkpoint_dir)


if __name__ == "__main__":

    main()
