
import random

import torch
import torch.nn.functional as F

from lipspeak.augmentations import VideoAugmentation


class AdvancedVideoAugmentation:

    def __init__(self):

        self.basic = VideoAugmentation()

        self.scale_probability = 0.30
        self.noise_probability = 0.25
        self.spatial_mask_probability = 0.20
        self.temporal_mask_probability = 0.20
        self.speed_probability = 0.25

    # ======================================
    # SPATIAL SCALING
    # ======================================

    def random_scale(self, video):

        channels, frames, height, width = video.shape

        scale = random.uniform(0.90, 1.10)

        new_height = max(
            1, round(height * scale)
        )

        new_width = max(
            1, round(width * scale)
        )

        # Treat temporal frames as a batch.

        x = video.permute(1, 0, 2, 3)

        x = F.interpolate(
            x,
            size=(new_height, new_width),
            mode="bilinear",
            align_corners=False
        )

        pad_height = max(
            0, height - new_height
        )

        pad_width = max(
            0, width - new_width
        )

        if pad_height or pad_width:

            x = F.pad(
                x,
                (
                    pad_width // 2,
                    pad_width - pad_width // 2,
                    pad_height // 2,
                    pad_height - pad_height // 2
                ),
                mode="replicate"
            )

        start_y = (
            x.shape[-2] - height
        ) // 2

        start_x = (
            x.shape[-1] - width
        ) // 2

        x = x[
            :,
            :,
            start_y:start_y + height,
            start_x:start_x + width
        ]

        return x.permute(
            1, 0, 2, 3
        ).contiguous()

    # ======================================
    # GAUSSIAN NOISE
    # ======================================

    def gaussian_noise(self, video):

        std = random.uniform(
            0.005, 0.025
        )

        noise = (
            torch.randn_like(video) * std
        )

        return video + noise

    # ======================================
    # SPATIAL MASKING
    # ======================================

    def spatial_mask(self, video):

        video = video.clone()

        _, _, height, width = video.shape

        mask_height = random.randint(4, 10)

        mask_width = random.randint(8, 20)

        y = random.randint(
            0, height - mask_height
        )

        x = random.randint(
            0, width - mask_width
        )

        fill = video.mean()

        video[
            :,
            :,
            y:y + mask_height,
            x:x + mask_width
        ] = fill

        return video

    # ======================================
    # TEMPORAL MASKING
    # ======================================

    def temporal_mask(self, video):

        video = video.clone()

        total_frames = video.shape[1]

        mask_length = random.randint(2, 5)

        start = random.randint(
            1,
            total_frames - mask_length
        )

        replacement = video[
            :, start - 1:start
        ].clone()

        video[
            :, start:start + mask_length
        ] = replacement

        return video

    # ======================================
    # TEMPORAL SPEED VARIATION
    # ======================================

    def temporal_speed(self, video):

        total_frames = video.shape[1]

        speed = random.uniform(
            0.90, 1.10
        )

        positions = (
            torch.arange(
                total_frames,
                dtype=torch.float32,
                device=video.device
            ) * speed
        )

        positions = positions.clamp(
            0, total_frames - 1
        )

        lower = positions.floor().long()

        upper = (
            lower + 1
        ).clamp(
            max=total_frames - 1
        )

        weights = (
            positions - lower
        ).view(1, -1, 1, 1)

        return (
            video[:, lower] * (1 - weights)
            + video[:, upper] * weights
        )

    # ======================================
    # AUGMENTATION PIPELINE
    # ======================================

    def __call__(self, video):

        video = self.basic(video)

        if random.random() < self.scale_probability:

            video = self.random_scale(video)

        if random.random() < self.noise_probability:

            video = self.gaussian_noise(video)

        if random.random() < self.spatial_mask_probability:

            video = self.spatial_mask(video)

        if random.random() < self.temporal_mask_probability:

            video = self.temporal_mask(video)

        if random.random() < self.speed_probability:

            video = self.temporal_speed(video)

        return video.clamp(
            0.0, 1.0
        ).contiguous()
