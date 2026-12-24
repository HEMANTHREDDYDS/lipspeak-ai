
import random

import torch
import torch.nn.functional as F


class VideoAugmentation:

    def __init__(
        self,
        flip_probability=0.5,
        brightness_probability=0.4,
        contrast_probability=0.4,
        translation_probability=0.3,
        max_translation=4
    ):

        self.flip_probability = flip_probability
        self.brightness_probability = brightness_probability
        self.contrast_probability = contrast_probability
        self.translation_probability = translation_probability
        self.max_translation = max_translation

    def __call__(self, video):

        # Input: (C, T, H, W)
        # Pixel range: [0, 1]

        # Horizontal flip
        if random.random() < self.flip_probability:

            video = torch.flip(
                video,
                dims=[-1]
            )

        # Brightness adjustment
        if random.random() < self.brightness_probability:

            factor = random.uniform(0.85, 1.15)

            video = video * factor

        # Contrast adjustment
        if random.random() < self.contrast_probability:

            factor = random.uniform(0.85, 1.15)

            mean = video.mean()

            video = (
                (video - mean) * factor
                + mean
            )

        # Consistent spatial translation
        if random.random() < self.translation_probability:

            _, _, height, width = video.shape

            padding = self.max_translation

            dx = random.randint(-padding, padding)
            dy = random.randint(-padding, padding)

            padded = F.pad(
                video,
                (padding, padding, padding, padding),
                mode="replicate"
            )

            y = padding + dy
            x = padding + dx

            video = padded[
                :,
                :,
                y:y + height,
                x:x + width
            ]

        return video.clamp(0.0, 1.0)
