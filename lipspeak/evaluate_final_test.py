
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import jiwer
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from tqdm import tqdm
from torch.utils.data import DataLoader

from lipspeak.model_v3 import LipSpeakNetV3
from lipspeak.dataset_v3 import LipSpeakDatasetV3
from lipspeak.dataloader_v3 import multitask_collate_fn
from lipspeak.decoder import GreedyCTCDecoder
from lipspeak.decoder import calculate_metrics
from lipspeak.hybrid_decoder_v3 import HybridCTCPositionDecoder
from lipspeak.grid_grammar import is_valid_sentence


CONFIG_PATH = Path(
    "configs/final/model_config.json"
)

MANIFEST_PATH = Path(
    "models/final/model_manifest.json"
)

TEST_PATH = Path(
    "data/processed/v3/splits/test_encoded.csv"
)

OUTPUT_DIR = Path(
    "reports/final/test"
)

PREPARATION_PATH = (
    OUTPUT_DIR / "test_preparation_summary.json"
)

VALIDATION_ERROR_PATH = Path(
    "reports/final/error_analysis/"
    "error_analysis_summary.json"
)

VALIDATION_ABLATION_PATH = Path(
    "reports/final/ablation/"
    "ablation_summary.json"
)

POSITIONS = [
    "Command",
    "Colour",
    "Preposition",
    "Letter",
    "Digit",
    "Adverb"
]

DECODERS = {
    "greedy": "CTC Greedy",
    "grammar_beam": "CTC Grammar Beam",
    "position": "Position Only",
    "hybrid": "Optimized Hybrid"
}

BATCH_SIZE = 16
SEED = 42
BOOTSTRAP_ITERATIONS = 10000


def read_json(path):

    with open(path) as file:
        return json.load(file)


def save_json(data, path):

    with open(path, "w") as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False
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


def normalize(text):

    return " ".join(
        str(text).lower().split()
    )


def load_frozen_model(device):

    config = read_json(CONFIG_PATH)

    manifest = read_json(MANIFEST_PATH)

    preparation = read_json(
        PREPARATION_PATH
    )

    checkpoint_path = Path(
        config["checkpoint_path"]
    )

    assert manifest["model_frozen"]

    assert preparation["preparation_passed"]

    assert preparation["test_speakers"] == ["s6"]

    assert not preparation["speaker_leakage"]

    assert not preparation["sample_leakage"]

    assert calculate_sha256(
        checkpoint_path
    ) == manifest["sha256"]

    assert calculate_sha256(
        TEST_PATH
    ) == preparation["test_csv_sha256"]

    assert config["checkpoint_epoch"] == 7

    decoder_config = config["decoder"]

    assert decoder_config["beam_width"] == 5

    assert decoder_config["candidate_count"] == 8

    assert decoder_config["beta"] == 3.0

    assert decoder_config["grammar_constrained"]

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

    model.requires_grad_(False)

    parameter_count = sum(

        parameter.numel()

        for parameter in model.parameters()
    )

    assert parameter_count == 1460399

    print("Frozen checkpoint integrity: VERIFIED")

    print("Test dataset integrity: VERIFIED")

    print("Model epoch:", checkpoint["epoch"])

    print("Parameters:", parameter_count)

    print("Device:", device)

    return model, config, manifest


def word_error_count(reference, prediction):

    result = jiwer.process_words(

        reference,

        prediction
    )

    return (

        result.substitutions

        + result.deletions

        + result.insertions
    )


def character_error_count(reference, prediction):

    result = jiwer.process_characters(

        reference,

        prediction
    )

    return (

        result.substitutions

        + result.deletions

        + result.insertions
    )


def calculate_bootstrap_intervals(
    references,
    predictions
):

    rng = np.random.default_rng(SEED)

    word_errors = np.asarray([

        word_error_count(a, b)

        for a, b in zip(
            references,
            predictions
        )
    ])

    character_errors = np.asarray([

        character_error_count(a, b)

        for a, b in zip(
            references,
            predictions
        )
    ])

    word_lengths = np.asarray([

        len(text.split())

        for text in references
    ])

    character_lengths = np.asarray([

        len(text)

        for text in references
    ])

    exact = np.asarray([

        a == b

        for a, b in zip(
            references,
            predictions
        )
    ])

    wer_values = []

    cer_values = []

    accuracy_values = []

    for _ in range(BOOTSTRAP_ITERATIONS):

        indices = rng.integers(

            0,

            len(references),

            size=len(references)
        )

        wer_values.append(

            word_errors[indices].sum()

            / word_lengths[indices].sum()
        )

        cer_values.append(

            character_errors[indices].sum()

            / character_lengths[indices].sum()
        )

        accuracy_values.append(

            exact[indices].mean()
        )

    results = []

    for metric, values in [

        ("wer", wer_values),

        ("cer", cer_values),

        ("sentence_accuracy", accuracy_values)
    ]:

        lower, upper = np.percentile(

            values,

            [2.5, 97.5]
        )

        results.append({

            "metric": metric,

            "ci95_lower": float(lower),

            "ci95_upper": float(upper),

            "bootstrap_iterations":
                BOOTSTRAP_ITERATIONS
        })

    return results


def analyse_decoders(df):

    references = df["actual"].tolist()

    results = []

    for column, name in DECODERS.items():

        predictions = df[column].tolist()

        metrics = calculate_metrics(

            references,

            predictions
        )

        word_errors = sum(

            word_error_count(a, b)

            for a, b in zip(
                references,
                predictions
            )
        )

        correct_sentences = sum(

            a == b

            for a, b in zip(
                references,
                predictions
            )
        )

        results.append({

            "decoder": name,

            "samples": len(df),

            "wer": float(metrics["wer"]),

            "cer": float(metrics["cer"]),

            "sentence_accuracy":
                float(metrics["sentence_accuracy"]),

            "correct_sentences":
                int(correct_sentences),

            "total_word_errors":
                int(word_errors),

            "valid_sentence_rate": float(

                np.mean([

                    is_valid_sentence(text)

                    for text in predictions
                ])
            ),

            "preselected_final_decoder":
                column == "hybrid"
        })

    result_df = pd.DataFrame(results)

    result_df.to_csv(

        OUTPUT_DIR / "decoder_comparison.csv",

        index=False
    )

    return result_df


def analyse_positions(df):

    records = []

    confusion_counter = Counter()

    error_distribution = Counter()

    sample_errors = []

    for row in df.itertuples(index=False):

        actual = row.actual.split()

        predicted = row.hybrid.split()

        assert len(actual) == 6

        assert len(predicted) == 6

        errors = 0

        for index, position in enumerate(
            POSITIONS
        ):

            correct = (
                actual[index] == predicted[index]
            )

            if not correct:

                errors += 1

                confusion_counter[(

                    position,

                    actual[index],

                    predicted[index]

                )] += 1

            records.append({

                "speaker_id": row.speaker_id,

                "video_id": row.video_id,

                "position": position,

                "actual": actual[index],

                "predicted": predicted[index],

                "correct": correct
            })

        error_distribution[errors] += 1

        sample_errors.append(errors)

    df["position_errors"] = sample_errors

    position_df = pd.DataFrame(records)

    position_summary = (

        position_df.groupby(

            "position",

            sort=False
        )

        .agg(

            samples=("correct", "count"),

            correct=("correct", "sum"),

            accuracy=("correct", "mean")
        )

        .reset_index()
    )

    position_summary["errors"] = (

        position_summary["samples"]

        - position_summary["correct"]
    )

    validation = read_json(
        VALIDATION_ERROR_PATH
    )

    validation_lookup = {

        row["position"]: row["accuracy"]

        for row in validation["position_accuracy"]
    }

    position_summary["validation_accuracy"] = (

        position_summary["position"].map(
            validation_lookup
        )
    )

    position_summary["test_minus_validation_pp"] = (

        position_summary["accuracy"]

        - position_summary["validation_accuracy"]

    ) * 100

    position_summary.to_csv(

        OUTPUT_DIR / "position_accuracy.csv",

        index=False
    )

    position_df.to_csv(

        OUTPUT_DIR / "position_predictions.csv",

        index=False
    )

    confusion_records = [

        {

            "position": position,

            "actual": actual,

            "predicted": predicted,

            "count": int(count)
        }

        for (

            position,

            actual,

            predicted

        ), count in confusion_counter.most_common()
    ]

    pd.DataFrame(

        confusion_records,

        columns=[

            "position",

            "actual",

            "predicted",

            "count"
        ]

    ).to_csv(

        OUTPUT_DIR / "word_confusions.csv",

        index=False
    )

    distribution = {

        str(errors): int(
            error_distribution[errors]
        )

        for errors in range(7)
    }

    assert sum(
        distribution.values()
    ) == len(df)

    return (

        position_summary,

        confusion_records,

        distribution
    )


def compare_validation_test(
    config,
    test_metrics
):

    validation = config["validation_metrics"]

    records = []

    for metric in [

        "wer",

        "cer",

        "sentence_accuracy"
    ]:

        validation_value = float(
            validation[metric]
        )

        test_value = float(
            test_metrics[metric]
        )

        records.append({

            "metric": metric,

            "validation": validation_value,

            "test": test_value,

            "test_minus_validation_pp": (

                test_value

                - validation_value

            ) * 100
        })

    comparison = pd.DataFrame(records)

    comparison.to_csv(

        OUTPUT_DIR / "validation_vs_test.csv",

        index=False
    )

    return comparison


def generate_plots(
    decoder_df,
    comparison,
    position_summary,
    error_distribution
):

    # Validation versus test metrics.

    labels = [

        "WER",

        "CER",

        "Sentence Accuracy"
    ]

    x = np.arange(len(labels))

    width = 0.35

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    bars1 = ax.bar(

        x - width / 2,

        comparison["validation"] * 100,

        width,

        label="Validation"
    )

    bars2 = ax.bar(

        x + width / 2,

        comparison["test"] * 100,

        width,

        label="Held-out Test"
    )

    ax.bar_label(
        bars1,
        fmt="%.2f%%",
        padding=3
    )

    ax.bar_label(
        bars2,
        fmt="%.2f%%",
        padding=3
    )

    ax.set_xticks(x)

    ax.set_xticklabels(labels)

    ax.set_ylabel("Percentage")

    ax.set_title(
        "LipSpeak AI — Validation vs Unseen Speaker"
    )

    ax.legend()

    ax.set_ylim(

        0,

        max(

            10,

            comparison[
                ["validation", "test"]
            ].to_numpy().max() * 120
        )
    )

    fig.tight_layout()

    fig.savefig(

        OUTPUT_DIR / "validation_vs_test.png",

        dpi=180
    )

    plt.close(fig)

    # Position-level recognition accuracy.

    x = np.arange(len(POSITIONS))

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    ax.bar(

        x - width / 2,

        position_summary[
            "validation_accuracy"
        ] * 100,

        width,

        label="Validation"
    )

    ax.bar(

        x + width / 2,

        position_summary[
            "accuracy"
        ] * 100,

        width,

        label="Held-out Test"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(POSITIONS)

    ax.set_ylabel("Accuracy (%)")

    ax.set_ylim(0, 105)

    ax.set_title(
        "Position Recognition — Generalization"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(

        OUTPUT_DIR / "position_accuracy.png",

        dpi=180
    )

    plt.close(fig)

    # Error distribution.

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    bars = ax.bar(

        list(error_distribution.keys()),

        list(error_distribution.values())
    )

    ax.bar_label(
        bars,
        padding=3
    )

    ax.set_xlabel(
        "Incorrect word positions per sentence"
    )

    ax.set_ylabel("Number of videos")

    ax.set_title(
        "Held-out Test — Sentence Error Distribution"
    )

    fig.tight_layout()

    fig.savefig(

        OUTPUT_DIR / "error_distribution.png",

        dpi=180
    )

    plt.close(fig)

    # Test decoder comparison.

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    bars = ax.bar(

        decoder_df["decoder"],

        decoder_df["wer"] * 100
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=3
    )

    ax.set_ylabel("Word Error Rate (%)")

    ax.set_title(
        "Held-out Test — Decoder Comparison"
    )

    ax.tick_params(
        axis="x",
        rotation=15
    )

    fig.tight_layout()

    fig.savefig(

        OUTPUT_DIR / "decoder_comparison.png",

        dpi=180
    )

    plt.close(fig)


@torch.inference_mode()
def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Avoid accidentally overwriting
    # the original held-out evaluation.

    if (OUTPUT_DIR / "test_summary.json").exists():

        raise FileExistsError(

            "Final test results already exist. "

            "Preserve the original evaluation."
        )

    torch.manual_seed(SEED)

    np.random.seed(SEED)

    torch.set_num_threads(2)

    device = select_device()

    model, config, manifest = load_frozen_model(
        device
    )

    decoder_config = config["decoder"]

    greedy_decoder = GreedyCTCDecoder()

    hybrid_decoder = HybridCTCPositionDecoder(

        beam_width=decoder_config["beam_width"],

        candidate_count=decoder_config[
            "candidate_count"
        ]
    )

    beta = decoder_config["beta"]

    dataset = LipSpeakDatasetV3(

        metadata_path=str(TEST_PATH),

        augmentation="none"
    )

    assert len(dataset) == 1000

    loader = DataLoader(

        dataset,

        batch_size=BATCH_SIZE,

        shuffle=False,

        num_workers=0,

        collate_fn=multitask_collate_fn
    )

    records = []

    forward_seconds = 0.0

    candidate_scoring_seconds = 0.0

    hybrid_selection_seconds = 0.0

    greedy_seconds = 0.0

    transfer_seconds = 0.0

    processed_keys = set()

    print("\nFINAL HELD-OUT TEST EVALUATION")

    print("Speaker: s6")

    print("Samples:", len(dataset))

    print("Batch size:", BATCH_SIZE)

    print("Beam width:", decoder_config["beam_width"])

    print("Candidates:", decoder_config["candidate_count"])

    print("Beta:", beta)

    print("Model weights: FROZEN")

    print("Augmentation: DISABLED\n")

    evaluation_start = time.perf_counter()

    for batch in tqdm(

        loader,

        desc="Evaluating unseen speaker"
    ):

        assert set(
            batch["speaker_ids"]
        ) == {"s6"}

        synchronize(device)

        start = time.perf_counter()

        videos = batch["videos"].to(device)

        synchronize(device)

        transfer_seconds += (

            time.perf_counter() - start
        )

        start = time.perf_counter()

        outputs = model(videos)

        synchronize(device)

        forward_seconds += (

            time.perf_counter() - start
        )

        start = time.perf_counter()

        ctc_logits = (

            outputs["ctc_logits"]

            .detach()

            .float()

            .cpu()
        )

        position_logits = [

            logits.detach().float().cpu()

            for logits in outputs["position_logits"]
        ]

        transfer_seconds += (

            time.perf_counter() - start
        )

        assert torch.isfinite(
            ctc_logits
        ).all()

        assert all(

            torch.isfinite(logits).all()

            for logits in position_logits
        )

        # CTC greedy decoding.

        start = time.perf_counter()

        greedy_predictions = greedy_decoder.decode(
            ctc_logits
        )

        greedy_seconds += (

            time.perf_counter() - start
        )

        # Reuse the original optimized
        # hybrid decoder candidate scoring.

        start = time.perf_counter()

        scored_samples = hybrid_decoder.score_batch(

            ctc_logits,

            position_logits
        )

        candidate_scoring_seconds += (

            time.perf_counter() - start
        )

        # Frozen beta selection.

        start = time.perf_counter()

        hybrid_predictions = [

            hybrid_decoder.select_candidate(

                sample,

                beta=beta
            )

            for sample in scored_samples
        ]

        hybrid_selection_seconds += (

            time.perf_counter() - start
        )

        batch_count = len(
            batch["video_ids"]
        )

        assert len(scored_samples) == batch_count

        assert len(hybrid_predictions) == batch_count

        for index in range(batch_count):

            speaker_id = batch["speaker_ids"][index]

            video_id = batch["video_ids"][index]

            key = (speaker_id, video_id)

            assert key not in processed_keys

            processed_keys.add(key)

            actual = normalize(

                batch["transcripts"][index]
            )

            hybrid = normalize(

                hybrid_predictions[index]
            )

            assert is_valid_sentence(actual)

            assert is_valid_sentence(hybrid)

            sample = scored_samples[index]

            records.append({

                "speaker_id": speaker_id,

                "video_id": video_id,

                "actual": actual,

                "greedy": normalize(

                    greedy_predictions[index]
                ),

                "grammar_beam": normalize(

                    sample["grammar_prediction"]
                ),

                "position": normalize(

                    sample["position_prediction"]
                ),

                "hybrid": hybrid,

                "hybrid_correct": actual == hybrid,

                "hybrid_word_errors":

                    word_error_count(
                        actual,
                        hybrid
                    ),

                "hybrid_valid":

                    is_valid_sentence(hybrid)
            })

    evaluation_seconds = (

        time.perf_counter() - evaluation_start
    )

    df = pd.DataFrame(records)

    assert len(df) == 1000

    assert not df.duplicated(

        ["speaker_id", "video_id"]

    ).any()

    metadata = pd.read_csv(TEST_PATH)

    expected_keys = set(

        zip(

            metadata["speaker_id"],

            metadata["video_id"]
        )
    )

    assert processed_keys == expected_keys

    # Evaluate every decoder.

    decoder_df = analyse_decoders(df)

    final_metrics = decoder_df.loc[

        decoder_df["preselected_final_decoder"]

    ].iloc[0].to_dict()

    # Position-level error analysis.

    (

        position_summary,

        confusions,

        error_distribution

    ) = analyse_positions(df)

    assert int(

        position_summary["errors"].sum()

    ) == final_metrics["total_word_errors"]

    df.to_csv(

        OUTPUT_DIR / "test_predictions.csv",

        index=False
    )

    df.sort_values(

        "position_errors",

        ascending=False

    ).head(100).to_csv(

        OUTPUT_DIR / "worst_predictions.csv",

        index=False
    )

    # Validation versus test comparison.

    comparison = compare_validation_test(

        config,

        final_metrics
    )

    # Bootstrap uncertainty intervals.

    bootstrap = calculate_bootstrap_intervals(

        df["actual"].tolist(),

        df["hybrid"].tolist()
    )

    pd.DataFrame(bootstrap).to_csv(

        OUTPUT_DIR / "bootstrap_confidence_intervals.csv",

        index=False
    )

    # Inference performance.

    sample_count = len(df)

    processing_seconds = (

        forward_seconds

        + candidate_scoring_seconds

        + hybrid_selection_seconds
    )

    benchmark = {

        "device": str(device),

        "batch_size": BATCH_SIZE,

        "samples": sample_count,

        "forward_seconds": forward_seconds,

        "candidate_scoring_seconds":
            candidate_scoring_seconds,

        "hybrid_selection_seconds":
            hybrid_selection_seconds,

        "greedy_seconds": greedy_seconds,

        "transfer_seconds": transfer_seconds,

        "forward_ms_per_video":

            forward_seconds / sample_count * 1000,

        "candidate_scoring_ms_per_video":

            candidate_scoring_seconds

            / sample_count * 1000,

        "processing_ms_per_video":

            processing_seconds

            / sample_count * 1000,

        "processing_videos_per_second":

            sample_count / processing_seconds,

        "evaluation_wall_seconds":

            evaluation_seconds,

        "evaluation_wall_ms_per_video":

            evaluation_seconds

            / sample_count * 1000,

        "includes_raw_video_preprocessing": False,

        "includes_network_latency": False,

        "batched_average_not_single_request_latency":
            True
    }

    save_json(

        benchmark,

        OUTPUT_DIR / "inference_benchmark.json"
    )

    generate_plots(

        decoder_df,

        comparison,

        position_summary,

        error_distribution
    )

    # Verify the frozen checkpoint remains unchanged.

    assert calculate_sha256(

        Path(config["checkpoint_path"])

    ) == manifest["sha256"]

    summary = {

        "model": "LipSpeakNetV3",

        "model_version": "3.0.0",

        "checkpoint_epoch": 7,

        "dataset": "held_out_test",

        "test_speaker": "s6",

        "samples": sample_count,

        "reference_words": sample_count * 6,

        "device": str(device),

        "decoder": decoder_config,

        "test_metrics": json.loads(

            pd.Series(final_metrics).to_json()
        ),

        "word_accuracy": float(

            1.0 - final_metrics["wer"]
        ),

        "validation_vs_test": json.loads(

            comparison.to_json(
                orient="records"
            )
        ),

        "decoder_comparison": json.loads(

            decoder_df.to_json(
                orient="records"
            )
        ),

        "position_accuracy": json.loads(

            position_summary.to_json(
                orient="records"
            )
        ),

        "error_distribution": error_distribution,

        "sentences_with_at_most_one_error": (

            error_distribution["0"]

            + error_distribution["1"]
        ),

        "top_10_word_confusions":

            confusions[:10],

        "bootstrap_confidence_intervals":

            bootstrap,

        "inference_benchmark": benchmark,

        "checkpoint_integrity_verified": True,

        "test_dataset_integrity_verified": True,

        "speaker_leakage": False,

        "sample_leakage": False,

        "model_weights_updated": False,

        "decoder_configuration_changed": False,

        "test_model_inference_performed": True,

        "evaluation_completed": True
    }

    save_json(

        summary,

        OUTPUT_DIR / "test_summary.json"
    )

    print("\nFINAL TEST DECODER COMPARISON\n")

    print(

        decoder_df.to_string(index=False)
    )

    print("\nVALIDATION VS TEST\n")

    print(

        comparison.to_string(index=False)
    )

    print("\nPOSITION ACCURACY\n")

    print(

        position_summary.to_string(index=False)
    )

    print("\nFINAL HELD-OUT TEST SUMMARY\n")

    print(

        json.dumps(
            summary,
            indent=4
        )
    )

    print(

        "\nAll reports saved to:",

        OUTPUT_DIR
    )


if __name__ == "__main__":

    main()
