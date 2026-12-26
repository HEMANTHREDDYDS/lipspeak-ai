
import json
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from lipspeak.decoder import calculate_metrics
from lipspeak.grid_grammar import is_valid_sentence


CONFIG_PATH = Path(
    "configs/final/model_config.json"
)

PREDICTIONS_PATH = Path(
    "reports/final/validation/"
    "validation_predictions.csv"
)

OUTPUT_DIR = Path(
    "reports/final/ablation"
)

POSITIONS = [
    "Command",
    "Colour",
    "Preposition",
    "Letter",
    "Digit",
    "Adverb"
]

SEED = 42
BOOTSTRAP_ITERATIONS = 10000


def normalize(text):

    return " ".join(
        str(text).lower().split()
    )


def resolve_column(df, candidates):

    for column in candidates:

        if column in df.columns:

            return column

    raise ValueError(
        f"No matching prediction column.\n"
        f"Expected one of: {candidates}\n"
        f"Available columns: {list(df.columns)}"
    )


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


def paired_bootstrap(
    baseline_errors,
    hybrid_errors,
    reference_lengths
):

    rng = np.random.default_rng(SEED)

    baseline_errors = np.asarray(
        baseline_errors
    )

    hybrid_errors = np.asarray(
        hybrid_errors
    )

    reference_lengths = np.asarray(
        reference_lengths
    )

    sample_count = len(reference_lengths)

    differences = []

    for _ in range(BOOTSTRAP_ITERATIONS):

        indices = rng.integers(
            0,
            sample_count,
            size=sample_count
        )

        denominator = (
            reference_lengths[indices].sum()
        )

        improvement = (

            baseline_errors[indices].sum()

            - hybrid_errors[indices].sum()

        ) / denominator

        differences.append(improvement)

    differences = np.asarray(
        differences
    )

    lower, upper = np.percentile(
        differences,
        [2.5, 97.5]
    )

    return {

        "wer_improvement_pp": float(

            (
                baseline_errors.sum()
                - hybrid_errors.sum()
            )

            / reference_lengths.sum()

            * 100
        ),

        "ci95_lower_pp":
            float(lower * 100),

        "ci95_upper_pp":
            float(upper * 100),

        "bootstrap_iterations":
            BOOTSTRAP_ITERATIONS,

        "interval_excludes_zero":
            bool(lower > 0 or upper < 0),

        "positive_improvement_supported":
            bool(lower > 0)
    }


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(CONFIG_PATH) as file:

        config = json.load(file)

    beta = config["decoder"]["beta"]

    df = pd.read_csv(
        PREDICTIONS_PATH,
        keep_default_na=False
    )

    assert len(df) == 1000

    assert set(df["speaker_id"]) == {"s5"}

    assert not df.duplicated(
        ["speaker_id", "video_id"]
    ).any()

    print("\nAvailable prediction columns:")

    print(df.columns.tolist())

    decoder_columns = {

        "CTC Greedy": resolve_column(

            df,

            [
                "greedy",
                "ctc_greedy",
                "greedy_prediction",
                "ctc_greedy_prediction"
            ]
        ),

        "CTC Grammar Beam": resolve_column(

            df,

            [
                "grammar_beam",
                "ctc_grammar_beam",
                "ctc_grammar",
                "grammar",
                "grammar_beam_prediction",
                "ctc_grammar_prediction",
                "ctc_beam"
            ]
        ),

        "Position Only": resolve_column(

            df,

            [
                "position",
                "position_prediction",
                "position_only",
                "position_argmax"
            ]
        ),

        "Optimized Hybrid": resolve_column(

            df,

            [
                f"hybrid_beta_{beta:g}",
                f"hybrid_beta_{beta}"
            ]
        )
    }

    references = [

        normalize(text)

        for text in df["actual"]
    ]

    assert all(
        is_valid_sentence(text)
        for text in references
    )

    reference_lengths = np.asarray([

        len(text.split())

        for text in references
    ])

    results = []

    position_records = []

    sample_records = df[
        ["speaker_id", "video_id"]
    ].copy()

    sample_records["actual"] = references

    decoder_errors = {}

    decoder_predictions = {}

    for decoder_name, column in (
        decoder_columns.items()
    ):

        predictions = [

            normalize(text)

            for text in df[column]
        ]

        decoder_predictions[
            decoder_name
        ] = predictions

        metrics = calculate_metrics(
            references,
            predictions
        )

        valid_mask = np.asarray([

            is_valid_sentence(text)

            for text in predictions
        ])

        exact_mask = np.asarray([

            actual == predicted

            for actual, predicted in zip(
                references,
                predictions
            )
        ])

        errors = np.asarray([

            word_error_count(
                actual,
                predicted
            )

            for actual, predicted in zip(
                references,
                predictions
            )
        ])

        decoder_errors[
            decoder_name
        ] = errors

        calculated_wer = (

            errors.sum()

            / reference_lengths.sum()
        )

        assert np.isclose(
            calculated_wer,
            metrics["wer"]
        )

        results.append({

            "decoder": decoder_name,

            "samples": len(references),

            "wer": metrics["wer"],

            "cer": metrics["cer"],

            "sentence_accuracy":
                metrics["sentence_accuracy"],

            "correct_sentences":
                int(exact_mask.sum()),

            "total_word_errors":
                int(errors.sum()),

            "valid_sentence_rate":
                float(valid_mask.mean())
        })

        slug = (

            decoder_name.lower()

            .replace(" ", "_")
        )

        sample_records[
            f"{slug}_prediction"
        ] = predictions

        sample_records[
            f"{slug}_word_errors"
        ] = errors

        sample_records[
            f"{slug}_correct"
        ] = exact_mask

        # Position accuracy is calculated
        # only for grammar-valid predictions.

        valid_indices = np.flatnonzero(
            valid_mask
        )

        for index, position in enumerate(
            POSITIONS
        ):

            correct = sum(

                references[i].split()[index]

                == predictions[i].split()[index]

                for i in valid_indices
            )

            position_records.append({

                "decoder": decoder_name,

                "position": position,

                "evaluable_samples":
                    len(valid_indices),

                "correct": int(correct),

                "accuracy": (

                    correct / len(valid_indices)

                    if len(valid_indices)

                    else None
                ),

                "coverage":
                    float(valid_mask.mean())
            })

    result_df = pd.DataFrame(
        results
    ).sort_values(

        ["wer", "cer", "sentence_accuracy"],

        ascending=[True, True, False]
    )

    result_df.insert(

        0,

        "rank",

        range(1, len(result_df) + 1)
    )

    result_df.to_csv(

        OUTPUT_DIR / "ablation_comparison.csv",

        index=False
    )

    position_df = pd.DataFrame(
        position_records
    )

    position_df.to_csv(

        OUTPUT_DIR / "position_comparison.csv",

        index=False
    )

    sample_records.to_csv(

        OUTPUT_DIR / "sample_comparison.csv",

        index=False
    )

    hybrid_result = next(

        result

        for result in results

        if result["decoder"]
        == "Optimized Hybrid"
    )

    # Verify frozen model validation metrics.

    for metric in [

        "wer",
        "cer",
        "sentence_accuracy"
    ]:

        assert np.isclose(

            hybrid_result[metric],

            config["validation_metrics"][metric],

            atol=1e-8,

            rtol=0
        )

    # Paired bootstrap comparisons.

    bootstrap_records = []

    correction_records = []

    hybrid_predictions = decoder_predictions[
        "Optimized Hybrid"
    ]

    hybrid_errors = decoder_errors[
        "Optimized Hybrid"
    ]

    for baseline_name in decoder_columns:

        if baseline_name == "Optimized Hybrid":

            continue

        baseline_errors = decoder_errors[
            baseline_name
        ]

        comparison = paired_bootstrap(

            baseline_errors,

            hybrid_errors,

            reference_lengths
        )

        comparison["baseline"] = baseline_name

        comparison["comparison"] = (
            "Optimized Hybrid"
        )

        bootstrap_records.append(
            comparison
        )

        baseline_predictions = (
            decoder_predictions[baseline_name]
        )

        baseline_correct = np.asarray([

            a == b

            for a, b in zip(
                references,
                baseline_predictions
            )
        ])

        hybrid_correct = np.asarray([

            a == b

            for a, b in zip(
                references,
                hybrid_predictions
            )
        ])

        correction_records.append({

            "baseline": baseline_name,

            "sentences_corrected": int(

                (
                    ~baseline_correct
                    & hybrid_correct
                ).sum()
            ),

            "sentences_regressed": int(

                (
                    baseline_correct
                    & ~hybrid_correct
                ).sum()
            ),

            "both_correct": int(

                (
                    baseline_correct
                    & hybrid_correct
                ).sum()
            ),

            "both_incorrect": int(

                (
                    ~baseline_correct
                    & ~hybrid_correct
                ).sum()
            ),

            "net_word_errors_reduced": int(

                baseline_errors.sum()

                - hybrid_errors.sum()
            )
        })

    bootstrap_df = pd.DataFrame(
        bootstrap_records
    )

    bootstrap_df.to_csv(

        OUTPUT_DIR
        / "bootstrap_confidence_intervals.csv",

        index=False
    )

    correction_df = pd.DataFrame(
        correction_records
    )

    correction_df.to_csv(

        OUTPUT_DIR / "correction_analysis.csv",

        index=False
    )

    # Plot decoder performance.

    plot_metrics = [

        ("wer", "Word Error Rate (%)", "wer"),

        ("cer", "Character Error Rate (%)", "cer"),

        (
            "sentence_accuracy",
            "Exact Sentence Accuracy (%)",
            "sentence_accuracy"
        ),

        (
            "valid_sentence_rate",
            "Grammar Validity (%)",
            "grammar_validity"
        )
    ]

    for metric, ylabel, filename in plot_metrics:

        fig, ax = plt.subplots(
            figsize=(11, 6)
        )

        values = result_df[metric] * 100

        bars = ax.bar(

            result_df["decoder"],

            values
        )

        ax.bar_label(
            bars,
            fmt="%.2f%%",
            padding=4
        )

        ax.set_ylabel(ylabel)

        ax.set_title(
            f"Decoder Ablation — {ylabel}"
        )

        ax.set_ylim(

            0,

            max(
                5,
                float(values.max()) * 1.18
            )
        )

        ax.tick_params(
            axis="x",
            rotation=15
        )

        fig.tight_layout()

        fig.savefig(

            OUTPUT_DIR / f"{filename}.png",

            dpi=180
        )

        plt.close(fig)

    # Compare position accuracy for decoders
    # with full grammar-valid coverage.

    full_coverage = position_df[

        position_df["coverage"] == 1.0
    ]

    if not full_coverage.empty:

        table = full_coverage.pivot(

            index="position",

            columns="decoder",

            values="accuracy"

        ).reindex(POSITIONS)

        ax = (table * 100).plot(

            kind="bar",

            figsize=(13, 6)
        )

        ax.set_ylabel("Position accuracy (%)")

        ax.set_title(
            "Word Position Decoder Ablation"
        )

        ax.set_ylim(0, 105)

        ax.tick_params(
            axis="x",
            rotation=0
        )

        fig = ax.get_figure()

        fig.tight_layout()

        fig.savefig(

            OUTPUT_DIR
            / "position_accuracy.png",

            dpi=180
        )

        plt.close(fig)

    # Plot paired bootstrap intervals.

    means = bootstrap_df[
        "wer_improvement_pp"
    ].to_numpy()

    lower = bootstrap_df[
        "ci95_lower_pp"
    ].to_numpy()

    upper = bootstrap_df[
        "ci95_upper_pp"
    ].to_numpy()

    fig, ax = plt.subplots(
        figsize=(11, 5)
    )

    ax.errorbar(

        means,

        bootstrap_df["baseline"],

        xerr=[

            np.maximum(means - lower, 0),

            np.maximum(upper - means, 0)
        ],

        fmt="o",

        capsize=5
    )

    ax.axvline(
        0,
        linestyle="--"
    )

    ax.set_xlabel(
        "Hybrid WER improvement "
        "(percentage points)"
    )

    ax.set_title(
        "Paired Bootstrap 95% Confidence Intervals"
    )

    fig.tight_layout()

    fig.savefig(

        OUTPUT_DIR
        / "bootstrap_confidence_intervals.png",

        dpi=180
    )

    plt.close(fig)

    summary = {

        "model": "LipSpeakNetV3",

        "model_version": "3.0.0",

        "checkpoint_epoch":
            config["checkpoint_epoch"],

        "dataset": "validation",

        "samples": len(df),

        "reference_words":
            int(reference_lengths.sum()),

        "experiments":
            len(decoder_columns),

        "decoder_columns":
            decoder_columns,

        "best_decoder": json.loads(

            result_df.iloc[0].to_json()
        ),

        "decoder_comparison": json.loads(

            result_df.to_json(
                orient="records"
            )
        ),

        "bootstrap_comparison":
            bootstrap_records,

        "correction_analysis":
            correction_records,

        "bootstrap_seed": SEED,

        "bootstrap_iterations":
            BOOTSTRAP_ITERATIONS,

        "frozen_metrics_verified": True,

        "model_weights_updated": False,

        "test_dataset_loaded": False,

        "ablation_completed": True
    }

    with open(

        OUTPUT_DIR / "ablation_summary.json",

        "w"

    ) as file:

        json.dump(

            summary,

            file,

            indent=4,

            allow_nan=False
        )

    print("\nDECODER ABLATION RESULTS\n")

    print(
        result_df.to_string(index=False)
    )

    print("\nBOOTSTRAP COMPARISON\n")

    print(
        bootstrap_df.to_string(index=False)
    )

    print("\nCORRECTION ANALYSIS\n")

    print(
        correction_df.to_string(index=False)
    )

    print("\nFINAL ABLATION SUMMARY\n")

    print(
        json.dumps(
            summary,
            indent=4
        )
    )


if __name__ == "__main__":

    main()
