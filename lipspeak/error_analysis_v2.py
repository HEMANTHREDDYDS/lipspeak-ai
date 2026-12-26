
import json
from pathlib import Path
from collections import Counter

import jiwer
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from lipspeak.grid_grammar import is_valid_sentence


CONFIG_PATH = Path(
    "reports/v2/decoding/checkpoint_comparison/"
    "best_validation_config.json"
)

OUTPUT_DIR = Path(
    "reports/v2/error_analysis"
)

POSITIONS = [
    "Command",
    "Colour",
    "Preposition",
    "Letter",
    "Digit",
    "Adverb"
]


def normalize(text):

    return " ".join(str(text).lower().split())


def plot_confusion(counter, title, filename, limit=25):

    if not counter:
        return

    labels = Counter()

    for (actual, predicted), count in counter.items():

        labels[actual] += count
        labels[predicted] += count

    selected = [
        label
        for label, _ in labels.most_common(limit)
    ]

    matrix = pd.DataFrame(
        0,
        index=selected,
        columns=selected
    )

    for (actual, predicted), count in counter.items():

        if actual in selected and predicted in selected:

            matrix.loc[actual, predicted] += count

    matrix.to_csv(
        OUTPUT_DIR / filename.replace(".png", ".csv")
    )

    plt.figure(figsize=(13, 11))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Reds",
        linewidths=0.3
    )

    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=160
    )

    plt.close()


def extract_errors(
    result,
    substitutions,
    deletions,
    insertions
):

    for reference, hypothesis, alignment in zip(
        result.references,
        result.hypotheses,
        result.alignments
    ):

        for chunk in alignment:

            actual = reference[
                chunk.ref_start_idx:
                chunk.ref_end_idx
            ]

            predicted = hypothesis[
                chunk.hyp_start_idx:
                chunk.hyp_end_idx
            ]

            if chunk.type == "substitute":

                for ref, hyp in zip(actual, predicted):

                    substitutions[(ref, hyp)] += 1

            elif chunk.type == "delete":

                deletions.update(actual)

            elif chunk.type == "insert":

                insertions.update(predicted)


def save_substitutions(counter, filename):

    rows = [

        {
            "actual": actual,
            "predicted": predicted,
            "count": count
        }

        for (actual, predicted), count
        in counter.most_common()
    ]

    df = pd.DataFrame(
        rows,
        columns=["actual", "predicted", "count"]
    )

    df.to_csv(
        OUTPUT_DIR / filename,
        index=False
    )

    return df


def save_token_errors(counter, filename):

    df = pd.DataFrame(
        counter.most_common(),
        columns=["token", "count"]
    )

    df.to_csv(
        OUTPUT_DIR / filename,
        index=False
    )


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(CONFIG_PATH) as file:

        config = json.load(file)

    epoch = config["checkpoint_epoch"]
    width = config["beam_width"]
    decoder = config["decoder"]
    samples = config["samples"]

    prediction_path = Path(
        "reports/v2/decoding"
    ) / (
        f"epoch{epoch}_n{samples}_beam{width}"
    ) / "decoder_predictions.csv"

    df = pd.read_csv(
        prediction_path,
        keep_default_na=False
    )

    if len(df) != samples:

        raise RuntimeError(
            "Unexpected number of validation samples."
        )

    if set(df["speaker_id"]) != {"s5"}:

        raise RuntimeError(
            "Expected validation speaker s5 only."
        )

    if df.duplicated(
        ["speaker_id", "video_id"]
    ).any():

        raise RuntimeError(
            "Duplicate validation predictions."
        )

    word_substitutions = Counter()
    word_deletions = Counter()
    word_insertions = Counter()

    char_substitutions = Counter()
    char_deletions = Counter()
    char_insertions = Counter()

    position_correct = Counter()
    position_total = Counter()

    position_confusions = {
        position: Counter()
        for position in POSITIONS
    }

    word_error_distribution = Counter()

    word_totals = Counter()
    word_correct = Counter()

    records = []

    position_evaluable = 0

    references = []
    predictions = []

    for _, row in df.iterrows():

        actual = normalize(row["actual"])
        predicted = normalize(row[decoder])

        references.append(actual)
        predictions.append(predicted)

        actual_words = actual.split()
        predicted_words = predicted.split()

        word_result = jiwer.process_words(
            actual,
            predicted
        )

        char_result = jiwer.process_characters(
            actual,
            predicted
        )

        extract_errors(
            word_result,
            word_substitutions,
            word_deletions,
            word_insertions
        )

        extract_errors(
            char_result,
            char_substitutions,
            char_deletions,
            char_insertions
        )

        word_errors = (
            word_result.substitutions
            + word_result.deletions
            + word_result.insertions
        )

        word_error_distribution[word_errors] += 1

        if (
            len(actual_words) == 6
            and len(predicted_words) == 6
            and is_valid_sentence(actual)
            and is_valid_sentence(predicted)
        ):

            position_evaluable += 1

            for index, position in enumerate(POSITIONS):

                ref = actual_words[index]
                hyp = predicted_words[index]

                position_total[position] += 1
                word_totals[ref] += 1

                if ref == hyp:

                    position_correct[position] += 1
                    word_correct[ref] += 1

                else:

                    position_confusions[position][
                        (ref, hyp)
                    ] += 1

        records.append({

            "video_id": row["video_id"],

            "speaker_id": row["speaker_id"],

            "actual": actual,

            "predicted": predicted,

            "wer": word_result.wer,

            "cer": char_result.cer,

            "word_errors": word_errors,

            "substitutions":
                word_result.substitutions,

            "deletions":
                word_result.deletions,

            "insertions":
                word_result.insertions,

            "exact_match":
                actual == predicted
        })

    errors = pd.DataFrame(records)

    errors.to_csv(
        OUTPUT_DIR / "sentence_error_analysis.csv",
        index=False
    )

    errors[
        ~errors["exact_match"]
    ].sort_values(
        ["wer", "cer"],
        ascending=False
    ).head(100).to_csv(
        OUTPUT_DIR / "worst_predictions.csv",
        index=False
    )

    errors[
        errors["exact_match"]
    ].to_csv(
        OUTPUT_DIR / "correct_predictions.csv",
        index=False
    )

    word_confusion_df = save_substitutions(
        word_substitutions,
        "word_substitutions.csv"
    )

    char_confusion_df = save_substitutions(
        char_substitutions,
        "character_substitutions.csv"
    )

    save_token_errors(
        word_deletions,
        "word_deletions.csv"
    )

    save_token_errors(
        word_insertions,
        "word_insertions.csv"
    )

    save_token_errors(
        char_deletions,
        "character_deletions.csv"
    )

    save_token_errors(
        char_insertions,
        "character_insertions.csv"
    )

    position_rows = []

    for position in POSITIONS:

        total = position_total[position]
        correct = position_correct[position]

        position_rows.append({

            "position": position,

            "total": total,

            "correct": correct,

            "incorrect": total - correct,

            "accuracy": (
                correct / total if total else 0.0
            )
        })

        save_substitutions(
            position_confusions[position],
            f"{position.lower()}_confusions.csv"
        )

    position_df = pd.DataFrame(position_rows)

    position_df.to_csv(
        OUTPUT_DIR / "position_accuracy.csv",
        index=False
    )

    vocabulary_rows = []

    for word, total in word_totals.items():

        correct = word_correct[word]

        vocabulary_rows.append({

            "word": word,

            "occurrences": total,

            "correct": correct,

            "incorrect": total - correct,

            "accuracy": correct / total
        })

    vocabulary_df = pd.DataFrame(
        vocabulary_rows
    ).sort_values("accuracy")

    vocabulary_df.to_csv(
        OUTPUT_DIR / "vocabulary_accuracy.csv",
        index=False
    )

    distribution_df = pd.DataFrame(

        sorted(word_error_distribution.items()),

        columns=[
            "word_errors",
            "sentences"
        ]
    )

    distribution_df.to_csv(
        OUTPUT_DIR / "word_error_distribution.csv",
        index=False
    )

    # Position accuracy visualization

    plt.figure(figsize=(10, 6))

    values = position_df["accuracy"] * 100

    bars = plt.bar(
        position_df["position"],
        values
    )

    plt.bar_label(
        bars,
        fmt="%.1f%%",
        padding=3
    )

    plt.ylim(0, 110)
    plt.ylabel("Accuracy (%)")
    plt.title("GRID Sentence Position Accuracy")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "position_accuracy.png",
        dpi=160
    )

    plt.close()

    # Word error distribution

    plt.figure(figsize=(9, 5))

    bars = plt.bar(
        distribution_df["word_errors"].astype(str),
        distribution_df["sentences"]
    )

    plt.bar_label(bars, padding=3)

    plt.xlabel("Word errors per sentence")
    plt.ylabel("Number of sentences")
    plt.title("Sentence Error Distribution")
    plt.margins(y=0.15)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "word_error_distribution.png",
        dpi=160
    )

    plt.close()

    # Most difficult vocabulary

    difficult = vocabulary_df.head(15)

    plt.figure(figsize=(10, 7))

    plt.barh(
        difficult["word"],
        difficult["accuracy"] * 100
    )

    plt.gca().invert_yaxis()
    plt.xlim(0, 100)
    plt.xlabel("Accuracy (%)")
    plt.title("15 Most Difficult Vocabulary Words")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "difficult_vocabulary.png",
        dpi=160
    )

    plt.close()

    plot_confusion(
        word_substitutions,
        "Word Substitution Confusion Matrix",
        "word_confusion_matrix.png"
    )

    plot_confusion(
        char_substitutions,
        "Character Substitution Confusion Matrix",
        "character_confusion_matrix.png",
        limit=28
    )

    for position in POSITIONS:

        plot_confusion(
            position_confusions[position],
            f"{position} Confusion Matrix",
            f"{position.lower()}_confusion_matrix.png"
        )

    corpus_words = jiwer.process_words(
        references,
        predictions
    )

    corpus_chars = jiwer.process_characters(
        references,
        predictions
    )

    exact_accuracy = float(
        errors["exact_match"].mean()
    )

    if abs(corpus_words.wer - config["wer"]) > 1e-8:

        raise RuntimeError("WER verification failed.")

    if abs(corpus_chars.cer - config["cer"]) > 1e-8:

        raise RuntimeError("CER verification failed.")

    if abs(
        exact_accuracy - config["sentence_accuracy"]
    ) > 1e-8:

        raise RuntimeError(
            "Sentence accuracy verification failed."
        )

    summary = {

        "dataset_version": "v2",

        "dataset": "validation",

        "checkpoint_epoch": epoch,

        "decoder": decoder,

        "beam_width": width,

        "samples": len(df),

        "wer": corpus_words.wer,

        "cer": corpus_chars.cer,

        "sentence_accuracy": exact_accuracy,

        "correct_sentences": int(
            errors["exact_match"].sum()
        ),

        "incorrect_sentences": int(
            (~errors["exact_match"]).sum()
        ),

        "total_word_errors": int(
            errors["word_errors"].sum()
        ),

        "word_substitutions":
            corpus_words.substitutions,

        "word_deletions":
            corpus_words.deletions,

        "word_insertions":
            corpus_words.insertions,

        "character_substitutions":
            corpus_chars.substitutions,

        "character_deletions":
            corpus_chars.deletions,

        "character_insertions":
            corpus_chars.insertions,

        "position_evaluable_samples":
            position_evaluable,

        "position_accuracy":
            position_df.to_dict(orient="records"),

        "weakest_position":
            position_df.loc[
                position_df["accuracy"].idxmin(),
                "position"
            ],

        "top_word_confusions":
            word_confusion_df.head(10).to_dict(
                orient="records"
            ),

        "top_character_confusions":
            char_confusion_df.head(10).to_dict(
                orient="records"
            ),

        "most_difficult_words":
            vocabulary_df.head(10).to_dict(
                orient="records"
            ),

        "word_error_distribution": {
            str(key): value
            for key, value
            in sorted(word_error_distribution.items())
        },

        "metrics_verified": True,

        "test_dataset_loaded": False
    }

    with open(
        OUTPUT_DIR / "error_analysis_summary.json",
        "w"
    ) as file:

        json.dump(summary, file, indent=4)

    print("\nPOSITION ACCURACY\n")

    display = position_df.copy()

    display["accuracy"] = (
        display["accuracy"] * 100
    ).round(2)

    print(display.to_string(index=False))

    print("\nTOP WORD CONFUSIONS\n")

    print(
        word_confusion_df.head(10)
        .to_string(index=False)
    )

    print("\nTOP CHARACTER CONFUSIONS\n")

    print(
        char_confusion_df.head(10)
        .to_string(index=False)
    )

    print("\nERROR ANALYSIS SUMMARY\n")

    print(json.dumps(summary, indent=4))

    print("\nError analysis completed.")
    print("Reports saved to:", OUTPUT_DIR)


if __name__ == "__main__":

    main()
