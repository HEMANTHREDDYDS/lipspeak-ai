
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


metadata = Path(
    "data/processed/pilot_mouth_dataset.csv"
)

df = pd.read_csv(metadata)

if df.empty:
    raise RuntimeError(
        "No processed mouth samples available."
    )

sample = df.sample(
    1,
    random_state=42
).iloc[0]

with np.load(sample["roi_path"]) as data:

    frames = data["frames"]

print("Speaker:", sample["speaker_id"])
print("Transcript:", sample["transcript"])
print("Tensor shape:", frames.shape)
print("Data type:", frames.dtype)
print("Minimum pixel:", frames.min())
print("Maximum pixel:", frames.max())

indices = np.linspace(
    0,
    len(frames) - 1,
    15,
    dtype=int
)

fig, axes = plt.subplots(
    3, 5,
    figsize=(15, 6)
)

for ax, index in zip(
    axes.flat,
    indices
):

    ax.imshow(
        frames[index].squeeze(),
        cmap="gray",
        vmin=0,
        vmax=255
    )

    ax.set_title(f"Frame {index}")
    ax.axis("off")

plt.suptitle(
    f"Transcript: {sample['transcript']}"
)

plt.tight_layout()

Path("reports/figures").mkdir(
    parents=True,
    exist_ok=True
)

plt.savefig(
    "reports/figures/mouth_extraction.png",
    dpi=150
)

plt.show()
