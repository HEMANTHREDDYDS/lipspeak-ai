
import torch
import torch.nn as nn


class LipSpeakCTCLoss(nn.Module):

    def __init__(
        self,
        blank_id=0,
        ctc_device="auto"
    ):

        super().__init__()

        self.ctc_device = ctc_device

        self.loss_fn = nn.CTCLoss(
            blank=blank_id,
            reduction="mean",
            zero_infinity=False
        )

    def forward(
        self,
        logits,
        targets,
        input_lengths,
        target_lengths
    ):

        # Input logits: (B, T, C)

        log_probs = logits.float().log_softmax(
            dim=-1
        )

        # CTC expects (T, B, C)

        log_probs = log_probs.permute(
            1, 0, 2
        ).contiguous()

        if self.ctc_device == "auto":

            device = logits.device

        else:

            device = torch.device(
                self.ctc_device
            )

        loss = self.loss_fn(

            log_probs.to(device),

            targets.to(
                device=device,
                dtype=torch.long
            ),

            input_lengths.cpu(),

            target_lengths.cpu()
        )

        return loss
