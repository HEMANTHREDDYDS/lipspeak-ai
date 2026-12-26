
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


BASE_DIR = Path("reports/v2/decoding")
OUTPUT_DIR = BASE_DIR / "checkpoint_comparison"

CHECKPOINT_EPOCHS = [32, 40]
BEAM_WIDTH = 10
SAMPLES = 1000


def main():

    rows = []

    for epoch in CHECKPOINT_EPOCHS:

        path = (
            BASE_DIR
            / f"epoch{epoch}_n{SAMPLES}_beam{BEAM_WIDTH}"
            / "decoder_summary.json"
        )

        if not path.exists():

            raise FileNotFoundError(
                f"Missing evaluation results: {path}"
            )

        with open(path) as file:
            summary = json.load(file)

        if (
            summary["checkpoint_epoch"] != epoch
            or summary["samples"] != SAMPLES
            or summary["beam_width"] != BEAM_WIDTH
            or summary["dataset"] != "validation"
        ):

            raise RuntimeError(
                f"Invalid evaluation configuration: {path}"
            )

        for result in summary["results"]:

            rows.append({

                "checkpoint_epoch": epoch,

                "checkpoint": summary["checkpoint"],

                "beam_width": BEAM_WIDTH,

                "dataset": "validation",

                **result
            })

    df = pd.DataFrame(rows)

    if len(df) != 6:

        raise RuntimeError(
            "Expected six model-decoder configurations."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Rank by WER, CER, accuracy and latency.

    ranked = df.sort_values(

        [
            "wer",
            "cer",
            "sentence_accuracy",
            "seconds_per_video"
        ],

        ascending=[
            True,
            True,
            False,
            True
        ]

    ).reset_index(drop=True)

    ranked.insert(
        0,
        "rank",
        range(1, len(ranked) + 1)
    )

    ranked.to_csv(
        OUTPUT_DIR / "checkpoint_ranking.csv",
        index=False
    )

    best = ranked.iloc[0].to_dict()

    best["rank"] = int(best["rank"])

    best["checkpoint_epoch"] = int(
        best["checkpoint_epoch"]
    )

    best["beam_width"] = int(
        best["beam_width"]
    )

    best["samples"] = int(
        best["samples"]
    )

    best["correct_sentences"] = int(
        best["correct_sentences"]
    )

    best["selection_metric"] = "wer"

    with open(
        OUTPUT_DIR / "best_validation_config.json",
        "w"
    ) as file:

        json.dump(best, file, indent=4)

    # Display results as percentages.

    display = ranked.copy()

    for column in [
        "wer",
        "cer",
        "sentence_accuracy",
        "valid_sentence_rate"
    ]:

        display[column] = (
            display[column] * 100
        ).round(2)

    display["latency_ms"] = (
        display["seconds_per_video"] * 1000
    ).round(3)

    print("\n====================================")
    print("V2 CHECKPOINT AND DECODER COMPARISON")
    print("====================================\n")

    print(
        display[
            [
                "rank",
                "checkpoint_epoch",
                "decoder",
                "wer",
                "cer",
                "sentence_accuracy",
                "valid_sentence_rate",
                "latency_ms"
            ]
        ].to_string(index=False)
    )

    print("\nBEST VALIDATION CONFIGURATION\n")

    print(json.dumps(best, indent=4))

    # Generate comparison charts.

    plot_df = df.copy()

    plot_df["configuration"] = (

        "Epoch "

        + plot_df["checkpoint_epoch"].astype(str)

        + "\n"

        + plot_df["decoder"]
    )

    charts = [

        (
            "wer",
            "Word Error Rate",
            "WER (%)",
            "checkpoint_wer.png",
            100
        ),

        (
            "cer",
            "Character Error Rate",
            "CER (%)",
            "checkpoint_cer.png",
            100
        ),

        (
            "sentence_accuracy",
            "Exact Sentence Accuracy",
            "Accuracy (%)",
            "checkpoint_accuracy.png",
            100
        ),

        (
            "valid_sentence_rate",
            "Grammar Validity",
            "Valid sentences (%)",
            "checkpoint_grammar_validity.png",
            100
        ),

        (
            "seconds_per_video",
            "Decoding Latency",
            "Milliseconds per video",
            "checkpoint_latency.png",
            1000
        )
    ]

    for column, title, ylabel, filename, scale in charts:

        plt.figure(figsize=(12, 6))

        values = plot_df[column] * scale

        colors = [

            "#2563eb" if epoch == 32 else "#16a34a"

            for epoch in plot_df["checkpoint_epoch"]
        ]

        bars = plt.bar(
            plot_df["configuration"],
            values,
            color=colors
        )

        for bar, value in zip(bars, values):

            plt.annotate(
                f"{value:.2f}",
                (
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height()
                ),
                ha="center",
                va="bottom",
                xytext=(0, 3),
                textcoords="offset points"
            )

        plt.title(f"LipSpeak V2 - {title}")
        plt.ylabel(ylabel)
        plt.grid(axis="y", alpha=0.25)
        plt.margins(y=0.15)
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / filename,
            dpi=150
        )

        plt.close()

    print("\nCheckpoint comparison completed.")
    print("Reports saved to:", OUTPUT_DIR)
    print("Test dataset: NOT LOADED")


if __name__ == "__main__":
    main()
