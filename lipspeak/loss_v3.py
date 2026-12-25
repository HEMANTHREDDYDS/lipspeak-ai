
import torch
import torch.nn as nn

from lipspeak.loss import LipSpeakCTCLoss


class LipSpeakMultiTaskLoss(nn.Module):

    def __init__(
        self,
        blank_id=0,
        ctc_device="auto",
        auxiliary_weight=0.5,
        position_weights=(
            1.0, 1.0, 1.5,
            2.5, 1.0, 1.5
        )
    ):

        super().__init__()

        if len(position_weights) != 6:

            raise ValueError(
                "Expected six position weights."
            )

        if any(w <= 0 for w in position_weights):

            raise ValueError(
                "Position weights must be positive."
            )

        if auxiliary_weight < 0:

            raise ValueError(
                "Auxiliary weight cannot be negative."
            )

        self.ctc_loss = LipSpeakCTCLoss(

            blank_id=blank_id,

            ctc_device=ctc_device
        )

        self.classification_loss = (
            nn.CrossEntropyLoss()
        )

        self.auxiliary_weight = auxiliary_weight

        weights = torch.tensor(

            position_weights,

            dtype=torch.float32
        )

        self.register_buffer(

            "position_weights",

            weights / weights.sum()
        )

    def forward(
        self,
        outputs,
        targets,
        input_lengths,
        target_lengths,
        position_targets
    ):

        ctc = self.ctc_loss(

            outputs["ctc_logits"],

            targets,

            input_lengths,

            target_lengths
        )

        device = outputs["ctc_logits"].device

        ctc = ctc.to(device)

        position_targets = position_targets.to(
            device
        )

        losses = []

        for index, logits in enumerate(
            outputs["position_logits"]
        ):

            loss = self.classification_loss(

                logits.float(),

                position_targets[:, index]
            )

            losses.append(loss)

        position_losses = torch.stack(losses)

        weights = self.position_weights.to(
            device
        )

        auxiliary = (
            position_losses * weights
        ).sum()

        total = (

            ctc

            + self.auxiliary_weight * auxiliary
        )

        return {

            "loss": total,

            "ctc_loss": ctc,

            "auxiliary_loss": auxiliary,

            "position_losses": position_losses
        }
