
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from tqdm import tqdm
from torch.utils.data import DataLoader

from lipspeak.model_v3 import LipSpeakNetV3
from lipspeak.dataset_v3 import LipSpeakDatasetV3
from lipspeak.dataloader_v3 import multitask_collate_fn
from lipspeak.position_tokenizer import GRIDPositionTokenizer


CONFIG_PATH = Path(
    "configs/final/model_config.json"
)

MANIFEST_PATH = Path(
    "models/final/model_manifest.json"
)

DATASET_PATH = Path(
    "data/processed/v3/splits/validation_encoded.csv"
)

PREDICTIONS_PATH = Path(
    "reports/final/validation/validation_predictions.csv"
)

OUTPUT_DIR = Path(
    "reports/final/attention"
)

POSITIONS = [
    "Command",
    "Colour",
    "Preposition",
    "Letter",
    "Digit",
    "Adverb"
]


def select_device():

    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def normalize(text):

    return " ".join(
        text.lower().split()
    )


def calculate_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def load_final_model(device):

    with open(CONFIG_PATH) as file:
        config = json.load(file)

    with open(MANIFEST_PATH) as file:
        manifest = json.load(file)

    checkpoint_path = Path(
        config["checkpoint_path"]
    )

    assert manifest["model_frozen"]

    assert (
        calculate_sha256(checkpoint_path)
        == manifest["sha256"]
    ), "Checkpoint integrity verification failed."

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["epoch"] == 7

    model = LipSpeakNetV3(
        **checkpoint["model_config"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.to(device)
    model.eval()

    print("Frozen model loaded successfully.")
    print("Checkpoint integrity: VERIFIED")
    print("Checkpoint epoch:", checkpoint["epoch"])

    return model, config


def normalized_entropy(weights):

    weights = np.asarray(
        weights,
        dtype=np.float64
    )

    safe_weights = np.clip(
        weights,
        1e-12,
        1.0
    )

    entropy = -np.sum(
        weights * np.log(safe_weights)
    )

    return float(
        entropy / np.log(len(weights))
    )


def plot_attention_heatmap(
    attention,
    actual,
    predicted,
    output_path
):

    fig, ax = plt.subplots(
        figsize=(14, 6)
    )

    image = ax.imshow(
        attention,
        aspect="auto",
        cmap="viridis",
        interpolation="nearest"
    )

    ax.set_yticks(range(6))

    ax.set_yticklabels(POSITIONS)

    ax.set_xlabel("Resampled video frame index")

    ax.set_title(
        f"Temporal Attention Heatmap\n"
        f"Actual: {actual}\n"
        f"Hybrid prediction: {predicted}"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Attention weight"
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_attention_curves(
    attention,
    actual,
    predicted,
    output_path
):

    fig, ax = plt.subplots(
        figsize=(14, 6)
    )

    frames = np.arange(
        attention.shape[1]
    )

    for index, position in enumerate(
        POSITIONS
    ):

        ax.plot(
            frames,
            attention[index],
            label=position,
            linewidth=1.8
        )

    ax.set_xlabel(
        "Resampled video frame index"
    )

    ax.set_ylabel(
        "Attention weight"
    )

    ax.set_title(
        f"Position-Specific Attention Curves\n"
        f"Actual: {actual}\n"
        f"Hybrid prediction: {predicted}"
    )

    ax.legend(ncol=3)

    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_peak_mouth_frames(
    video,
    attention,
    actual,
    predicted,
    output_path
):

    # Input video shape: (1, 75, 64, 128)
    # Reverse dataset normalization.

    frames = (
        video[0].numpy() * 0.5 + 0.5
    )

    frames = np.clip(
        frames,
        0.0,
        1.0
    )

    actual_words = actual.split()

    predicted_words = predicted.split()

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(13, 7)
    )

    for index, ax in enumerate(
        axes.flat
    ):

        peak_frame = int(
            attention[index].argmax()
        )

        ax.imshow(
            frames[peak_frame],
            cmap="gray",
            vmin=0,
            vmax=1
        )

        correct = (
            actual_words[index]
            == predicted_words[index]
        )

        status = (
            "Correct" if correct
            else "Incorrect"
        )

        ax.set_title(
            f"{POSITIONS[index]} | {status}\n"
            f"Actual: {actual_words[index]}\n"
            f"Predicted: {predicted_words[index]}\n"
            f"Peak frame: {peak_frame}",
            fontsize=10
        )

        ax.axis("off")

    fig.suptitle(
        "Peak-Attention Mouth Regions",
        fontsize=15
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)


def select_visualization_samples(
    predictions,
    prediction_column,
    count
):

    predictions = predictions.copy()

    predictions["sentence_correct"] = (
        predictions["actual"]
        == predictions[prediction_column]
    )

    predictions["position_errors"] = [

        sum(
            a != b
            for a, b in zip(
                actual.split(),
                predicted.split()
            )
        )

        for actual, predicted in zip(
            predictions["actual"],
            predictions[prediction_column]
        )
    ]

    correct = predictions[
        predictions["sentence_correct"]
    ]

    incorrect = predictions[
        ~predictions["sentence_correct"]
    ]

    correct_count = min(
        count // 2,
        len(correct)
    )

    incorrect_count = min(
        count - correct_count,
        len(incorrect)
    )

    selected_correct = correct.sample(
        n=correct_count,
        random_state=42
    )

    selected_incorrect = incorrect.sample(
        n=incorrect_count,
        random_state=42
    )

    selected = pd.concat(
        [
            selected_correct,
            selected_incorrect
        ],
        ignore_index=True
    )

    return set(
        zip(
            selected["speaker_id"],
            selected["video_id"]
        )
    )


def plot_average_attention(
    attention,
    title,
    output_path
):

    fig, ax = plt.subplots(
        figsize=(13, 5)
    )

    image = ax.imshow(
        attention,
        aspect="auto",
        cmap="viridis",
        interpolation="nearest"
    )

    ax.set_yticks(range(6))

    ax.set_yticklabels(POSITIONS)

    ax.set_xlabel(
        "Resampled video frame index"
    )

    ax.set_title(title)

    fig.colorbar(
        image,
        ax=ax,
        label="Mean attention weight"
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=180
    )

    plt.close(fig)


@torch.inference_mode()
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--examples",
        type=int,
        default=12
    )

    args = parser.parse_args()

    if args.examples <= 0:

        raise ValueError(
            "Examples must be positive."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    example_dir = OUTPUT_DIR / "examples"

    example_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    device = select_device()

    model, config = load_final_model(
        device
    )

    tokenizer = GRIDPositionTokenizer()

    beta = config["decoder"]["beta"]

    prediction_column = (
        f"hybrid_beta_{beta:g}"
    )

    predictions = pd.read_csv(
        PREDICTIONS_PATH
    )

    assert len(predictions) == 1000

    assert set(
        predictions["speaker_id"]
    ) == {"s5"}

    assert not predictions.duplicated(
        ["speaker_id", "video_id"]
    ).any()

    prediction_lookup = {

        (
            row["speaker_id"],
            row["video_id"]
        ): {

            "actual": normalize(
                row["actual"]
            ),

            "predicted": normalize(
                row[prediction_column]
            )
        }

        for _, row in predictions.iterrows()
    }

    selected_samples = (
        select_visualization_samples(
            predictions,
            prediction_column,
            args.examples
        )
    )

    dataset = LipSpeakDatasetV3(
        metadata_path=str(DATASET_PATH),
        augmentation="none"
    )

    assert len(dataset) == 1000

    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0,
        collate_fn=multitask_collate_fn
    )

    records = []

    example_records = []

    all_attention = []

    correct_attention = []

    incorrect_attention = []

    processed_keys = set()

    print("\nFINAL TEMPORAL ATTENTION ANALYSIS")

    print("Device:", device)

    print("Validation samples:", len(dataset))

    print(
        "Selected visualization examples:",
        len(selected_samples)
    )

    print("Test dataset: NOT LOADED")

    for batch in tqdm(
        loader,
        desc="Extracting attention"
    ):

        assert set(
            batch["speaker_ids"]
        ) == {"s5"}

        videos = batch["videos"].to(
            device
        )

        outputs = model(videos)

        attention = (
            outputs["attention_weights"]
            .float()
            .cpu()
            .numpy()
        )

        position_probabilities = [

            logits.float()
            .softmax(dim=-1)
            .cpu()
            .numpy()

            for logits in outputs[
                "position_logits"
            ]
        ]

        assert attention.shape[1:] == (
            6, 75
        )

        assert np.isfinite(
            attention
        ).all()

        assert np.all(
            attention >= 0
        )

        assert np.allclose(
            attention.sum(axis=-1),
            1.0,
            atol=1e-5
        )

        for index in range(
            len(batch["video_ids"])
        ):

            speaker_id = (
                batch["speaker_ids"][index]
            )

            video_id = (
                batch["video_ids"][index]
            )

            key = (
                speaker_id,
                video_id
            )

            assert key not in processed_keys

            processed_keys.add(key)

            sample = prediction_lookup[key]

            actual = normalize(
                batch["transcripts"][index]
            )

            assert actual == sample["actual"]

            predicted = sample["predicted"]

            actual_words = actual.split()

            predicted_words = predicted.split()

            assert len(actual_words) == 6

            assert len(predicted_words) == 6

            sample_attention = attention[index]

            sentence_correct = (
                actual == predicted
            )

            all_attention.append(
                sample_attention
            )

            if sentence_correct:

                correct_attention.append(
                    sample_attention
                )

            else:

                incorrect_attention.append(
                    sample_attention
                )

            position_labels = [

                int(
                    probabilities[index].argmax()
                )

                for probabilities in
                position_probabilities
            ]

            position_prediction = (
                tokenizer.decode(
                    position_labels
                )
            )

            position_words = (
                position_prediction.split()
            )

            for position_index, position in enumerate(
                POSITIONS
            ):

                weights = sample_attention[
                    position_index
                ]

                probabilities = (
                    position_probabilities[
                        position_index
                    ][index]
                )

                hybrid_word_id = (
                    tokenizer.word_to_id[
                        position.lower()
                    ][
                        predicted_words[
                            position_index
                        ]
                    ]
                )

                top_five_mass = float(
                    np.sort(weights)[-5:].sum()
                )

                records.append({

                    "speaker_id": speaker_id,

                    "video_id": video_id,

                    "position": position,

                    "actual_word":
                        actual_words[
                            position_index
                        ],

                    "hybrid_word":
                        predicted_words[
                            position_index
                        ],

                    "position_head_word":
                        position_words[
                            position_index
                        ],

                    "hybrid_correct": (

                        actual_words[position_index]

                        == predicted_words[
                            position_index
                        ]
                    ),

                    "position_head_correct": (

                        actual_words[position_index]

                        == position_words[
                            position_index
                        ]
                    ),

                    "sentence_correct":
                        sentence_correct,

                    "peak_frame":
                        int(weights.argmax()),

                    "peak_attention":
                        float(weights.max()),

                    "attention_entropy":
                        normalized_entropy(
                            weights
                        ),

                    "top5_attention_mass":
                        top_five_mass,

                    "head_confidence":
                        float(
                            probabilities.max()
                        ),

                    "head_probability_of_hybrid_word":
                        float(
                            probabilities[
                                hybrid_word_id
                            ]
                        )
                })

            if key in selected_samples:

                status = (
                    "correct"
                    if sentence_correct
                    else "incorrect"
                )

                prefix = (
                    f"{status}_{speaker_id}_{video_id}"
                )

                plot_attention_heatmap(
                    sample_attention,
                    actual,
                    predicted,
                    example_dir
                    / f"{prefix}_heatmap.png"
                )

                plot_attention_curves(
                    sample_attention,
                    actual,
                    predicted,
                    example_dir
                    / f"{prefix}_curves.png"
                )

                plot_peak_mouth_frames(
                    batch["videos"][index],
                    sample_attention,
                    actual,
                    predicted,
                    example_dir
                    / f"{prefix}_mouth_frames.png"
                )

                np.save(
                    example_dir
                    / f"{prefix}_attention.npy",
                    sample_attention
                )

                example_records.append({

                    "speaker_id": speaker_id,

                    "video_id": video_id,

                    "actual": actual,

                    "hybrid_prediction":
                        predicted,

                    "position_prediction":
                        position_prediction,

                    "sentence_correct":
                        sentence_correct,

                    "file_prefix": prefix
                })

    assert processed_keys == set(
        prediction_lookup
    )

    attention_df = pd.DataFrame(
        records
    )

    assert len(attention_df) == 6000

    attention_df.to_csv(
        OUTPUT_DIR / "attention_statistics.csv",
        index=False
    )

    pd.DataFrame(
        example_records
    ).to_csv(
        OUTPUT_DIR / "selected_examples.csv",
        index=False
    )

    all_attention = np.stack(
        all_attention
    )

    correct_attention = np.stack(
        correct_attention
    )

    incorrect_attention = np.stack(
        incorrect_attention
    )

    assert all_attention.shape == (
        1000, 6, 75
    )

    assert len(correct_attention) == 446

    assert len(incorrect_attention) == 554

    average_attention = (
        all_attention.mean(axis=0)
    )

    average_correct = (
        correct_attention.mean(axis=0)
    )

    average_incorrect = (
        incorrect_attention.mean(axis=0)
    )

    np.save(
        OUTPUT_DIR / "all_attention.npy",
        all_attention
    )

    plot_average_attention(
        average_attention,
        "Mean Attention — All Validation Videos",
        OUTPUT_DIR / "mean_attention_all.png"
    )

    plot_average_attention(
        average_correct,
        "Mean Attention — Correct Sentences",
        OUTPUT_DIR / "mean_attention_correct.png"
    )

    plot_average_attention(
        average_incorrect,
        "Mean Attention — Incorrect Sentences",
        OUTPUT_DIR / "mean_attention_incorrect.png"
    )

    # Difference between average attention maps.

    difference = (
        average_correct - average_incorrect
    )

    bound = max(
        float(np.abs(difference).max()),
        1e-8
    )

    fig, ax = plt.subplots(
        figsize=(13, 5)
    )

    image = ax.imshow(
        difference,
        aspect="auto",
        cmap="coolwarm",
        vmin=-bound,
        vmax=bound
    )

    ax.set_yticks(range(6))

    ax.set_yticklabels(POSITIONS)

    ax.set_xlabel("Resampled frame index")

    ax.set_title(
        "Mean Attention Difference: "
        "Correct Minus Incorrect Sentences"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Attention difference"
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "attention_difference.png",
        dpi=180
    )

    plt.close(fig)

    # Aggregate statistics per word position.

    position_summary = (

        attention_df.groupby(
            "position",
            sort=False
        )

        .agg(

            samples=(
                "video_id", "count"
            ),

            hybrid_accuracy=(
                "hybrid_correct", "mean"
            ),

            position_head_accuracy=(
                "position_head_correct", "mean"
            ),

            mean_peak_frame=(
                "peak_frame", "mean"
            ),

            std_peak_frame=(
                "peak_frame", "std"
            ),

            mean_peak_attention=(
                "peak_attention", "mean"
            ),

            mean_attention_entropy=(
                "attention_entropy", "mean"
            ),

            mean_top5_attention_mass=(
                "top5_attention_mass", "mean"
            ),

            mean_head_confidence=(
                "head_confidence", "mean"
            )

        )

        .reset_index()
    )

    position_summary.to_csv(
        OUTPUT_DIR
        / "position_attention_summary.csv",
        index=False
    )

    correctness_summary = (

        attention_df.groupby(
            ["position", "hybrid_correct"],
            sort=False
        )

        .agg(

            samples=(
                "video_id", "count"
            ),

            mean_entropy=(
                "attention_entropy", "mean"
            ),

            mean_confidence=(
                "head_confidence", "mean"
            ),

            mean_top5_mass=(
                "top5_attention_mass", "mean"
            )

        )

        .reset_index()
    )

    correctness_summary.to_csv(
        OUTPUT_DIR
        / "correctness_attention_comparison.csv",
        index=False
    )

    # Mean peak-attention frame by position.

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    ax.errorbar(

        POSITIONS,

        position_summary[
            "mean_peak_frame"
        ],

        yerr=position_summary[
            "std_peak_frame"
        ],

        fmt="o-",

        capsize=5
    )

    ax.set_ylim(-1, 75)

    ax.set_ylabel(
        "Peak-attention frame index"
    )

    ax.set_title(
        "Temporal Attention Peaks by Position "
        "(Mean ± Standard Deviation)"
    )

    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "attention_peak_frames.png",
        dpi=180
    )

    plt.close(fig)

    # Entropy comparison.

    entropy_table = (
        correctness_summary.pivot(
            index="position",
            columns="hybrid_correct",
            values="mean_entropy"
        ).reindex(POSITIONS)
    )

    entropy_table = entropy_table.rename(
        columns={
            False: "Incorrect",
            True: "Correct"
        }
    )

    ax = entropy_table.plot(
        kind="bar",
        figsize=(11, 6)
    )

    ax.set_ylabel(
        "Normalized attention entropy"
    )

    ax.set_title(
        "Attention Entropy vs Recognition Correctness"
    )

    ax.set_ylim(0, 1.05)

    ax.tick_params(
        axis="x",
        rotation=0
    )

    fig = ax.get_figure()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "attention_entropy_comparison.png",
        dpi=180
    )

    plt.close(fig)

    # Position-head confidence comparison.

    confidence_table = (
        correctness_summary.pivot(
            index="position",
            columns="hybrid_correct",
            values="mean_confidence"
        ).reindex(POSITIONS)
    )

    confidence_table = confidence_table.rename(
        columns={
            False: "Incorrect",
            True: "Correct"
        }
    )

    ax = confidence_table.plot(
        kind="bar",
        figsize=(11, 6)
    )

    ax.set_ylabel(
        "Mean position-head confidence"
    )

    ax.set_title(
        "Position-Head Confidence vs "
        "Hybrid Recognition Correctness"
    )

    ax.set_ylim(0, 1.05)

    ax.tick_params(
        axis="x",
        rotation=0
    )

    fig = ax.get_figure()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "confidence_comparison.png",
        dpi=180
    )

    plt.close(fig)

    summary = {

        "model": "LipSpeakNetV3",

        "model_version": "3.0.0",

        "checkpoint_epoch": 7,

        "dataset": "validation",

        "device": str(device),

        "samples": len(dataset),

        "attention_tensor_shape":
            list(all_attention.shape),

        "position_records":
            len(attention_df),

        "correct_sentences":
            len(correct_attention),

        "incorrect_sentences":
            len(incorrect_attention),

        "visualization_examples":
            len(example_records),

        "mean_attention_entropy":
            float(
                attention_df[
                    "attention_entropy"
                ].mean()
            ),

        "mean_top5_attention_mass":
            float(
                attention_df[
                    "top5_attention_mass"
                ].mean()
            ),

        "position_attention_summary":
            json.loads(
                position_summary.to_json(
                    orient="records"
                )
            ),

        "correctness_comparison":
            json.loads(
                correctness_summary.to_json(
                    orient="records"
                )
            ),

        "checkpoint_integrity_verified": True,

        "attention_normalization_verified": True,

        "prediction_alignment_verified": True,

        "model_weights_updated": False,

        "test_dataset_loaded": False,

        "analysis_completed": True
    }

    with open(
        OUTPUT_DIR / "attention_summary.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print("\nPOSITION ATTENTION SUMMARY\n")

    print(
        position_summary.to_string(
            index=False
        )
    )

    print("\nFINAL ATTENTION SUMMARY\n")

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print(
        "\nReports saved to:",
        OUTPUT_DIR
    )


if __name__ == "__main__":

    main()
