
import json

from pathlib import Path
from collections import Counter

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
    "reports/final/error_analysis"
)

POSITIONS = [

    "Command",
    "Colour",
    "Preposition",
    "Letter",
    "Digit",
    "Adverb"
]

V2_ACCURACY = [

    0.963,
    0.946,
    0.854,
    0.659,
    0.951,
    0.852
]


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(CONFIG_PATH) as file:

        config = json.load(file)

    beta = config["decoder"]["beta"]

    prediction_column = (
        f"hybrid_beta_{beta:g}"
    )

    df = pd.read_csv(
        PREDICTIONS_PATH
    )

    assert len(df) == 1000

    assert set(df["speaker_id"]) == {"s5"}

    assert not df.duplicated(
        ["speaker_id", "video_id"]
    ).any()

    assert df["actual"].map(
        is_valid_sentence
    ).all()

    assert df[prediction_column].map(
        is_valid_sentence
    ).all()

    references = df["actual"].tolist()

    predictions = (
        df[prediction_column].tolist()
    )

    metrics = calculate_metrics(
        references,
        predictions
    )

    assert abs(
        metrics["wer"]
        - config["validation_metrics"]["wer"]
    ) < 1e-8

    assert abs(
        metrics["cer"]
        - config["validation_metrics"]["cer"]
    ) < 1e-8

    correct_by_position = [0] * 6

    confusion_counters = [
        Counter() for _ in range(6)
    ]

    vocabulary_total = Counter()

    vocabulary_correct = Counter()

    error_distribution = Counter()

    sentence_records = []

    for _, row in df.iterrows():

        actual = row["actual"].split()

        predicted = (
            row[prediction_column].split()
        )

        assert len(actual) == 6
        assert len(predicted) == 6

        errors = []

        for index, (
            reference,
            prediction
        ) in enumerate(
            zip(actual, predicted)
        ):

            key = (
                POSITIONS[index],
                reference
            )

            vocabulary_total[key] += 1

            if reference == prediction:

                correct_by_position[index] += 1

                vocabulary_correct[key] += 1

            else:

                confusion_counters[index][
                    (reference, prediction)
                ] += 1

                errors.append({

                    "position":
                        POSITIONS[index],

                    "actual":
                        reference,

                    "predicted":
                        prediction
                })

        error_distribution[
            len(errors)
        ] += 1

        sentence_records.append({

            "speaker_id":
                row["speaker_id"],

            "video_id":
                row["video_id"],

            "actual":
                row["actual"],

            "predicted":
                row[prediction_column],

            "position_errors":
                len(errors),

            "sentence_correct":
                len(errors) == 0,

            "error_details":
                json.dumps(errors)
        })

    sentence_df = pd.DataFrame(
        sentence_records
    )

    sentence_df.to_csv(
        OUTPUT_DIR
        / "sentence_error_analysis.csv",
        index=False
    )

    sentence_df.sort_values(
        "position_errors",
        ascending=False
    ).to_csv(
        OUTPUT_DIR / "worst_predictions.csv",
        index=False
    )

    sentence_df[
        sentence_df["sentence_correct"]
    ].to_csv(
        OUTPUT_DIR / "correct_predictions.csv",
        index=False
    )

    position_records = []

    confusion_records = []

    total_position_errors = sum(
        len(df) - correct
        for correct in correct_by_position
    )

    for index, position in enumerate(
        POSITIONS
    ):

        correct = correct_by_position[index]

        errors = len(df) - correct

        accuracy = correct / len(df)

        position_records.append({

            "position": position,

            "samples": len(df),

            "correct": correct,

            "errors": errors,

            "accuracy": accuracy,

            "v2_accuracy":
                V2_ACCURACY[index],

            "improvement_pp": (
                accuracy - V2_ACCURACY[index]
            ) * 100,

            "error_share": (
                errors / total_position_errors
                if total_position_errors
                else 0.0
            )
        })

        for (
            actual,
            predicted
        ), count in (
            confusion_counters[index]
            .most_common()
        ):

            confusion_records.append({

                "position": position,

                "actual": actual,

                "predicted": predicted,

                "count": count
            })

    position_df = pd.DataFrame(
        position_records
    )

    position_df.to_csv(
        OUTPUT_DIR / "position_accuracy.csv",
        index=False
    )

    confusion_df = pd.DataFrame(
        confusion_records
    ).sort_values(
        "count",
        ascending=False
    )

    confusion_df.to_csv(
        OUTPUT_DIR / "word_confusions.csv",
        index=False
    )

    vocabulary_records = []

    for (
        position,
        word
    ), total in vocabulary_total.items():

        correct = vocabulary_correct[
            (position, word)
        ]

        vocabulary_records.append({

            "position": position,

            "word": word,

            "samples": total,

            "correct": correct,

            "accuracy": correct / total
        })

    vocabulary_df = pd.DataFrame(
        vocabulary_records
    ).sort_values("accuracy")

    vocabulary_df.to_csv(
        OUTPUT_DIR / "vocabulary_accuracy.csv",
        index=False
    )

    distribution_df = pd.DataFrame([

        {

            "position_errors": count,

            "sentences":
                error_distribution[count],

            "percentage":
                error_distribution[count]
                / len(df) * 100
        }

        for count in range(7)
    ])

    distribution_df.to_csv(
        OUTPUT_DIR / "error_distribution.csv",
        index=False
    )

    # V2 versus V3 position accuracy

    x = list(range(6))

    plt.figure(figsize=(12, 6))

    plt.bar(
        [i - 0.18 for i in x],
        position_df["v2_accuracy"] * 100,
        width=0.36,
        label="V2 Grammar Beam"
    )

    plt.bar(
        [i + 0.18 for i in x],
        position_df["accuracy"] * 100,
        width=0.36,
        label="V3 Optimized Hybrid"
    )

    plt.xticks(x, POSITIONS)

    plt.ylabel("Accuracy (%)")

    plt.ylim(0, 105)

    plt.title(
        "V2 vs V3 Word Position Accuracy"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR
        / "position_accuracy_comparison.png",
        dpi=180
    )

    plt.close()

    # Error contribution by position

    plt.figure(figsize=(10, 6))

    plt.bar(
        position_df["position"],
        position_df["errors"]
    )

    plt.ylabel("Incorrect word positions")

    plt.title(
        "Final Model Error Contribution"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR
        / "position_error_contribution.png",
        dpi=180
    )

    plt.close()

    # Sentence error distribution

    plt.figure(figsize=(10, 6))

    plt.bar(
        distribution_df["position_errors"],
        distribution_df["sentences"]
    )

    plt.xlabel(
        "Incorrect positions per sentence"
    )

    plt.ylabel("Number of sentences")

    plt.title(
        "Sentence Error Distribution"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR
        / "sentence_error_distribution.png",
        dpi=180
    )

    plt.close()

    # Most frequent word confusions

    top_confusions = confusion_df.head(15)

    labels = (

        top_confusions["actual"]

        + " → "

        + top_confusions["predicted"]
    )

    plt.figure(figsize=(10, 8))

    plt.barh(
        labels,
        top_confusions["count"]
    )

    plt.gca().invert_yaxis()

    plt.xlabel("Occurrences")

    plt.title(
        "Top 15 Visual Speech Confusions"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "top_word_confusions.png",
        dpi=180
    )

    plt.close()

    # Position errors and edit-distance WER
    # are measured separately because
    # sequence alignment can differ.

    summary = {

        "model": "LipSpeakNetV3",

        "model_version": "3.0.0",

        "dataset": "validation",

        "samples": len(df),

        "decoder": config["decoder"],

        "metrics": metrics,

        "total_position_errors":
            total_position_errors,

        "mean_position_accuracy": (
            sum(correct_by_position)
            / (len(df) * 6)
        ),

        "correct_sentences":
            int(error_distribution[0]),

        "incorrect_sentences":
            int(len(df) - error_distribution[0]),

        "sentences_with_at_most_one_error": (
            error_distribution[0]
            + error_distribution[1]
        ),

        "position_accuracy": json.loads(
            position_df.to_json(
                orient="records"
            )
        ),

        "top_10_confusions": json.loads(
            confusion_df.head(10).to_json(
                orient="records"
            )
        ),

        "most_difficult_words": json.loads(
            vocabulary_df.head(10).to_json(
                orient="records"
            )
        ),

        "error_distribution": {

            str(count):
                int(error_distribution[count])

            for count in range(7)
        },

        "metrics_verified": True,

        "test_dataset_loaded": False
    }

    with open(
        OUTPUT_DIR
        / "error_analysis_summary.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nFINAL MODEL ERROR ANALYSIS\n")

    print(
        position_df.to_string(index=False)
    )

    print("\nTOP WORD CONFUSIONS\n")

    print(
        confusion_df.head(10)
        .to_string(index=False)
    )

    print("\nSUMMARY\n")

    print(
        json.dumps(
            summary,
            indent=4
        )
    )


if __name__ == "__main__":

    main()
