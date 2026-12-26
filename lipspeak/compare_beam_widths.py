
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


ROOT = Path("reports/decoding")
OUTPUT = ROOT / "beam_width_comparison"
FIGURES = Path("reports/figures")

OUTPUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

beam_widths = [10, 25, 50, 100]

records = []

for width in beam_widths:

    path = (
        ROOT
        / f"n100_beam{width}"
        / "decoder_summary.json"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Missing experiment: {path}"
        )

    with open(path) as file:
        summary = json.load(file)

    for result in summary["results"]:

        records.append({
            "beam_width": width,
            **result
        })


df = pd.DataFrame(records)

df.to_csv(
    OUTPUT / "all_decoder_experiments.csv",
    index=False
)

grammar = df[
    df["decoder"] == "grammar_beam"
].copy()

grammar = grammar.sort_values("beam_width")

grammar.to_csv(
    OUTPUT / "grammar_beam_comparison.csv",
    index=False
)


# ==========================================
# BEST BEAM WIDTH
# ==========================================

# Prioritize WER, followed by CER,
# sentence accuracy and decoding latency.

ranked = grammar.sort_values(
    by=[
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
)

best = ranked.iloc[0]

summary = {
    "dataset": "validation",
    "samples": int(best["samples"]),
    "decoder": "grammar_beam",
    "best_beam_width": int(best["beam_width"]),
    "wer": float(best["wer"]),
    "cer": float(best["cer"]),
    "sentence_accuracy": float(
        best["sentence_accuracy"]
    ),
    "valid_sentence_rate": float(
        best["valid_sentence_rate"]
    ),
    "seconds_per_video": float(
        best["seconds_per_video"]
    )
}

with open(
    OUTPUT / "best_decoder_config.json",
    "w"
) as file:

    json.dump(summary, file, indent=4)


# ==========================================
# ERROR RATE VISUALIZATION
# ==========================================

plt.figure(figsize=(10, 6))

plt.plot(
    grammar["beam_width"],
    grammar["wer"] * 100,
    marker="o",
    linewidth=2,
    label="WER"
)

plt.plot(
    grammar["beam_width"],
    grammar["cer"] * 100,
    marker="s",
    linewidth=2,
    label="CER"
)

plt.xlabel("Beam Width")
plt.ylabel("Error Rate (%)")
plt.title("LipSpeak AI - Beam Width Optimization")
plt.xticks(beam_widths)
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURES / "beam_width_optimization.png",
    dpi=150
)

plt.close()


# ==========================================
# SENTENCE ACCURACY
# ==========================================

plt.figure(figsize=(10, 6))

plt.bar(
    grammar["beam_width"].astype(str),
    grammar["sentence_accuracy"] * 100
)

plt.xlabel("Beam Width")
plt.ylabel("Sentence Accuracy (%)")
plt.title("LipSpeak AI - Decoder Accuracy")
plt.tight_layout()

plt.savefig(
    FIGURES / "beam_sentence_accuracy.png",
    dpi=150
)

plt.close()


# ==========================================
# DECODING LATENCY
# ==========================================

plt.figure(figsize=(10, 6))

plt.plot(
    grammar["beam_width"],
    grammar["seconds_per_video"] * 1000,
    marker="o",
    linewidth=2
)

plt.xlabel("Beam Width")
plt.ylabel("Milliseconds per Video")
plt.title("LipSpeak AI - Decoding Latency")
plt.xticks(beam_widths)
plt.tight_layout()

plt.savefig(
    FIGURES / "beam_decoding_latency.png",
    dpi=150
)

plt.close()


# ==========================================
# PRINT RESULTS
# ==========================================

display = grammar[[
    "beam_width",
    "wer",
    "cer",
    "sentence_accuracy",
    "valid_sentence_rate",
    "seconds_per_video"
]].copy()

for column in [
    "wer",
    "cer",
    "sentence_accuracy",
    "valid_sentence_rate"
]:

    display[column] = (
        display[column] * 100
    ).round(2)

print("\n========== BEAM WIDTH COMPARISON ==========")

print(display.to_string(index=False))

print("\n========== BEST DECODER CONFIG ==========")

print(json.dumps(summary, indent=4))

print("\nReports saved to:", OUTPUT)

print("Visualizations saved to:", FIGURES)
