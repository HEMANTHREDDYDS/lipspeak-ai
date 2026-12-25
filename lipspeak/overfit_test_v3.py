
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset

from lipspeak.dataset_v3 import LipSpeakDatasetV3

from lipspeak.dataloader_v3 import (
    multitask_collate_fn
)

from lipspeak.model_v3 import LipSpeakNetV3

from lipspeak.loss_v3 import LipSpeakMultiTaskLoss

from lipspeak.position_tokenizer import (
    GRIDPositionTokenizer
)

from lipspeak.decoder import (
    GreedyCTCDecoder,
    calculate_metrics
)


SEED = 42

OUTPUT_DIR = Path(
    "reports/v3/overfit"
)

CHECKPOINT_PATH = Path(
    "models/v3/pretrained/v2_epoch32.pt"
)

TRAIN_PATH = Path(
    "data/processed/v3/splits/train_encoded.csv"
)

POSITION_NAMES = [
    "Command",
    "Colour",
    "Preposition",
    "Letter",
    "Digit",
    "Adverb"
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


def freeze_backbone(model):

    for parameter in model.backbone.parameters():

        parameter.requires_grad = False

    model.backbone.eval()


def disable_dropout(model):

    for module in model.modules():

        if isinstance(
            module,
            (
                nn.Dropout,
                nn.Dropout2d,
                nn.Dropout3d
            )
        ):

            module.p = 0.0


def predict_positions(outputs):

    return torch.stack(

        [
            logits.argmax(dim=-1)

            for logits in outputs[
                "position_logits"
            ]
        ],

        dim=1
    )


@torch.inference_mode()
def evaluate(
    model,
    loader,
    criterion,
    tokenizer,
    decoder,
    device
):

    model.eval()

    total_loss = 0.0
    total_auxiliary_loss = 0.0
    total_ctc_loss = 0.0

    sample_count = 0

    position_correct = torch.zeros(
        6,
        dtype=torch.long
    )

    exact_correct = 0

    references = []
    position_predictions = []
    ctc_predictions = []

    for batch in loader:

        videos = batch["videos"].to(device)

        position_targets = batch[
            "position_targets"
        ].to(device)

        outputs = model(videos)

        losses = criterion(

            outputs,

            batch["targets"],

            batch["input_lengths"],

            batch["target_lengths"],

            position_targets
        )

        predicted = predict_positions(
            outputs
        )

        correct = predicted.eq(
            position_targets
        )

        position_correct += (
            correct.sum(dim=0).cpu()
        )

        exact_correct += int(

            correct.all(dim=1)
            .sum().cpu()
        )

        size = videos.shape[0]

        total_loss += (
            losses["loss"].item() * size
        )

        total_auxiliary_loss += (
            losses["auxiliary_loss"].item()
            * size
        )

        total_ctc_loss += (
            losses["ctc_loss"].item() * size
        )

        sample_count += size

        references.extend(
            batch["transcripts"]
        )

        position_predictions.extend([

            tokenizer.decode(labels)

            for labels in predicted.cpu().tolist()
        ])

        ctc_predictions.extend(

            decoder.decode(
                outputs["ctc_logits"]
            )
        )

    position_metrics = calculate_metrics(

        references,

        position_predictions
    )

    ctc_metrics = calculate_metrics(

        references,

        ctc_predictions
    )

    return {

        "loss":
            total_loss / sample_count,

        "auxiliary_loss":
            total_auxiliary_loss / sample_count,

        "ctc_loss":
            total_ctc_loss / sample_count,

        "position_accuracy":
            (
                position_correct.float()
                / sample_count
            ).tolist(),

        "mean_position_accuracy":
            float(position_correct.sum())
            / (sample_count * 6),

        "position_sentence_accuracy":
            exact_correct / sample_count,

        "position_wer":
            position_metrics["wer"],

        "position_cer":
            position_metrics["cer"],

        "ctc_wer":
            ctc_metrics["wer"],

        "ctc_cer":
            ctc_metrics["cer"],

        "ctc_sentence_accuracy":
            ctc_metrics["sentence_accuracy"],

        "references": references,

        "position_predictions":
            position_predictions,

        "ctc_predictions":
            ctc_predictions
    }


def plot_history(history):

    df = pd.DataFrame(history)

    df.to_csv(

        OUTPUT_DIR / "overfit_history.csv",

        index=False
    )

    # Auxiliary loss convergence.

    plt.figure(figsize=(10, 6))

    plt.plot(

        df["epoch"],

        df["auxiliary_loss"],

        linewidth=2,

        label="Auxiliary loss"
    )

    plt.plot(

        df["epoch"],

        df["ctc_loss"],

        linewidth=2,

        label="Frozen CTC loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("LipSpeak V3 - Overfit Loss")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR / "overfit_loss.png",

        dpi=160
    )

    plt.close()

    # Sentence and position accuracy.

    plt.figure(figsize=(10, 6))

    plt.plot(

        df["epoch"],

        df["position_sentence_accuracy"] * 100,

        label="Exact sentence accuracy",

        linewidth=2
    )

    plt.plot(

        df["epoch"],

        df["mean_position_accuracy"] * 100,

        label="Mean position accuracy",

        linewidth=2
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("LipSpeak V3 - Overfit Accuracy")
    plt.ylim(0, 105)
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR / "overfit_accuracy.png",

        dpi=160
    )

    plt.close()

    # Individual position accuracy.

    plt.figure(figsize=(12, 7))

    for name in POSITION_NAMES:

        column = f"{name.lower()}_accuracy"

        plt.plot(

            df["epoch"],

            df[column] * 100,

            label=name
        )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("V3 Position Learning Curves")
    plt.ylim(0, 105)
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR / "position_learning.png",

        dpi=160
    )

    plt.close()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--samples",
        type=int,
        default=16
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=100
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4
    )

    args = parser.parse_args()

    if min(
        args.samples,
        args.epochs,
        args.batch_size
    ) <= 0:

        raise ValueError(
            "Arguments must be positive."
        )

    set_seed(SEED)

    device = select_device()

    OUTPUT_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    dataset = LipSpeakDatasetV3(

        metadata_path=str(TRAIN_PATH),

        augmentation="none"
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    sample_count = min(
        args.samples,
        len(dataset)
    )

    indices = torch.randperm(

        len(dataset),

        generator=generator

    )[:sample_count].tolist()

    subset = Subset(
        dataset,
        indices
    )

    train_loader = DataLoader(

        subset,

        batch_size=args.batch_size,

        shuffle=True,

        generator=generator,

        num_workers=0,

        collate_fn=multitask_collate_fn
    )

    evaluation_loader = DataLoader(

        subset,

        batch_size=args.batch_size,

        shuffle=False,

        num_workers=0,

        collate_fn=multitask_collate_fn
    )

    model = LipSpeakNetV3()

    pretrained_epoch = model.load_pretrained_v2(

        str(CHECKPOINT_PATH)
    )

    model.to(device)

    freeze_backbone(model)

    disable_dropout(model)

    trainable_parameters = [

        parameter

        for parameter in model.parameters()

        if parameter.requires_grad
    ]

    optimizer = torch.optim.AdamW(

        trainable_parameters,

        lr=0.001,

        weight_decay=0.0
    )

    criterion = LipSpeakMultiTaskLoss(

        blank_id=0,

        ctc_device="auto",

        auxiliary_weight=0.5,

        position_weights=(
            1.0, 1.0, 1.5,
            2.5, 1.0, 1.5
        )
    ).to(device)

    tokenizer = GRIDPositionTokenizer()

    decoder = GreedyCTCDecoder()

    print("\nLIPSPEAK V3 OVERFIT TEST")

    print("Device:", device)
    print("Samples:", sample_count)
    print("Epochs:", args.epochs)
    print("Backbone: FROZEN")
    print("Augmentation: DISABLED")
    print("Dropout: DISABLED")

    print(

        "Trainable parameters:",

        sum(
            p.numel()
            for p in trainable_parameters
        )
    )

    print("Test dataset: NOT LOADED")

    initial = evaluate(

        model,

        evaluation_loader,

        criterion,

        tokenizer,

        decoder,

        device
    )

    print("\nINITIAL PERFORMANCE")

    print(

        "Auxiliary loss:",

        initial["auxiliary_loss"]
    )

    print(

        "Position sentence accuracy:",

        initial["position_sentence_accuracy"]
    )

    history = []

    perfect_epochs = 0

    start_time = time.perf_counter()

    for epoch in range(
        1,
        args.epochs + 1
    ):

        model.train()

        # Keep pretrained BatchNorm and LSTM
        # layers in evaluation mode.

        model.backbone.eval()

        for batch in train_loader:

            if {"s5", "s6"} & set(
                batch["speaker_ids"]
            ):

                raise RuntimeError(
                    "Speaker leakage detected."
                )

            videos = batch["videos"].to(
                device
            )

            position_targets = batch[
                "position_targets"
            ].to(device)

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
                    "Non-finite training loss."
                )

            loss.backward()

            gradient_norm = (
                torch.nn.utils.clip_grad_norm_(

                    trainable_parameters,

                    max_norm=5.0
                )
            )

            if not torch.isfinite(
                gradient_norm
            ):

                raise RuntimeError(
                    "Non-finite gradient norm."
                )

            optimizer.step()

        metrics = evaluate(

            model,

            evaluation_loader,

            criterion,

            tokenizer,

            decoder,

            device
        )

        record = {

            "epoch": epoch,

            "loss": metrics["loss"],

            "auxiliary_loss":
                metrics["auxiliary_loss"],

            "ctc_loss":
                metrics["ctc_loss"],

            "mean_position_accuracy":
                metrics["mean_position_accuracy"],

            "position_sentence_accuracy":
                metrics[
                    "position_sentence_accuracy"
                ],

            "position_wer":
                metrics["position_wer"],

            "position_cer":
                metrics["position_cer"]
        }

        for name, accuracy in zip(

            POSITION_NAMES,

            metrics["position_accuracy"]
        ):

            record[
                f"{name.lower()}_accuracy"
            ] = accuracy

        history.append(record)

        if (
            epoch == 1
            or epoch % 5 == 0
            or epoch == args.epochs
        ):

            print(

                f"Epoch {epoch:03d} | "

                f"Aux Loss: "
                f"{metrics['auxiliary_loss']:.4f} | "

                f"Position Acc: "
                f"{metrics['mean_position_accuracy']:.2%} | "

                f"Sentence Acc: "
                f"{metrics['position_sentence_accuracy']:.2%} | "

                f"WER: "
                f"{metrics['position_wer']:.2%}"
            )

        if (
            metrics["position_sentence_accuracy"]
            == 1.0
        ):

            perfect_epochs += 1

        else:

            perfect_epochs = 0

        if perfect_epochs >= 5:

            print(

                "\nPerfect memorization achieved "
                "for five consecutive epochs."
            )

            break

    final = evaluate(

        model,

        evaluation_loader,

        criterion,

        tokenizer,

        decoder,

        device
    )

    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    predictions = []

    for actual, position, ctc in zip(

        final["references"],

        final["position_predictions"],

        final["ctc_predictions"]
    ):

        predictions.append({

            "actual": actual,

            "position_prediction": position,

            "ctc_prediction": ctc,

            "position_correct":
                actual == position,

            "ctc_correct":
                actual == ctc
        })

    pd.DataFrame(predictions).to_csv(

        OUTPUT_DIR / "overfit_predictions.csv",

        index=False
    )

    plot_history(history)

    ctc_preserved = (

        initial["ctc_predictions"]

        == final["ctc_predictions"]
    )

    summary = {

        "model": "LipSpeakNetV3",

        "device": str(device),

        "pretrained_epoch": pretrained_epoch,

        "samples": sample_count,

        "epochs_completed": len(history),

        "backbone_frozen": True,

        "trainable_parameters": sum(

            p.numel()

            for p in trainable_parameters
        ),

        "initial_auxiliary_loss":
            initial["auxiliary_loss"],

        "final_auxiliary_loss":
            final["auxiliary_loss"],

        "auxiliary_loss_reduction":

            1.0 - (

                final["auxiliary_loss"]

                / max(
                    initial["auxiliary_loss"],
                    1e-12
                )
            ),

        "initial_position_accuracy":
            initial["mean_position_accuracy"],

        "final_position_accuracy":
            final["mean_position_accuracy"],

        "final_position_sentence_accuracy":
            final["position_sentence_accuracy"],

        "final_position_wer":
            final["position_wer"],

        "final_position_cer":
            final["position_cer"],

        "position_accuracy_by_head": dict(

            zip(

                POSITION_NAMES,

                final["position_accuracy"]
            )
        ),

        "initial_ctc_loss":
            initial["ctc_loss"],

        "final_ctc_loss":
            final["ctc_loss"],

        "ctc_predictions_preserved":
            ctc_preserved,

        "perfect_memorization":

            final["position_sentence_accuracy"]
            == 1.0,

        "elapsed_seconds":
            elapsed_seconds,

        "test_dataset_loaded": False
    }

    with open(

        OUTPUT_DIR / "overfit_summary.json",

        "w"

    ) as file:

        json.dump(

            summary,

            file,

            indent=4
        )

    print("\nFINAL OVERFIT PREDICTIONS\n")

    for prediction in predictions:

        print(

            "Actual:   ",

            prediction["actual"]
        )

        print(

            "Predicted:",

            prediction["position_prediction"]
        )

        print()

    print("\nOVERFIT TEST SUMMARY\n")

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nReports saved to:", OUTPUT_DIR)

    print(
        "Original pretrained checkpoint unchanged."
    )


if __name__ == "__main__":

    main()
