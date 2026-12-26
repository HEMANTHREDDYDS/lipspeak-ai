
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


BASE_DIR = Path("reports/v2/decoding")
OUTPUT_DIR = BASE_DIR / "optimization"

BEAM_WIDTHS = [10, 25, 50, 100]


def main():

    rows = []
    missing = []

    for width in BEAM_WIDTHS:

        path = (
            BASE_DIR
            / f"epoch32_n100_beam{width}"
            / "decoder_summary.json"
        )

        if not path.exists():
            missing.append(width)
            continue

        with open(path) as file:
            summary = json.load(file)

        if (
            summary["checkpoint_epoch"] != 32
            or summary["samples"] != 100
            or summary["beam_width"] != width
            or summary["dataset"] != "validation"
        ):
            raise RuntimeError(
                f"Unexpected experiment configuration: {path}"
            )

        for result in summary["results"]:

            rows.append({
                "beam_width": width,
                **result
            })

    if missing:

        print("\nMissing beam width experiments:", missing)

        for width in missing:

            print(
                "caffeinate -i python -m "
                "lipspeak.compare_decoders_v2 "
                f"--limit 100 --beam-width {width} "
                "--checkpoint best"
            )

        print("\nComplete these experiments first.")
        return

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = pd.DataFrame(rows)

    df.to_csv(
        OUTPUT_DIR / "all_experiments.csv",
        index=False
    )

    grammar = df[
        df["decoder"] == "grammar_beam"
    ].copy()

    grammar = grammar.sort_values(
        [
            "wer",
            "cer",
            "sentence_accuracy",
            "seconds_per_video"
        ],
        ascending=[True, True, False, True]
    )

    grammar.to_csv(
        OUTPUT_DIR / "grammar_beam_ranking.csv",
        index=False
    )

    best = grammar.iloc[0].to_dict()

    best["beam_width"] = int(best["beam_width"])
    best["checkpoint_epoch"] = 32
    best["dataset"] = "validation"

    with open(
        OUTPUT_DIR / "best_decoder_config.json",
        "w"
    ) as file:

        json.dump(best, file, indent=4)

    display = grammar.copy()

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
    ).round(2)

    print("\nGRAMMAR BEAM SEARCH RANKING\n")

    print(
        display[
            [
                "beam_width",
                "wer",
                "cer",
                "sentence_accuracy",
                "valid_sentence_rate",
                "latency_ms"
            ]
        ].to_string(index=False)
    )

    print("\nBEST DECODER CONFIGURATION\n")

    print(json.dumps(best, indent=4))

    # Generate optimization visualizations

    plot_df = grammar.sort_values("beam_width")

    widths = plot_df["beam_width"].astype(str)

    charts = [
        (
            "wer",
            "Word Error Rate",
            "WER (%)",
            "beam_wer.png",
            100
        ),
        (
            "cer",
            "Character Error Rate",
            "CER (%)",
            "beam_cer.png",
            100
        ),
        (
            "sentence_accuracy",
            "Sentence Accuracy",
            "Accuracy (%)",
            "beam_accuracy.png",
            100
        ),
        (
            "seconds_per_video",
            "Decoding Latency",
            "Milliseconds per video",
            "beam_latency.png",
            1000
        )
    ]

    for column, title, ylabel, filename, scale in charts:

        plt.figure(figsize=(9, 5))

        plt.plot(
            widths,
            plot_df[column] * scale,
            marker="o",
            linewidth=2
        )

        plt.title(f"LipSpeak V2 - {title}")
        plt.xlabel("Beam Width")
        plt.ylabel(ylabel)
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / filename,
            dpi=150
        )

        plt.close()

    print("\nOptimization completed successfully.")
    print("Reports saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
