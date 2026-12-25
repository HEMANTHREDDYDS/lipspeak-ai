
import json
import time
from pathlib import Path

import torch

from lipspeak.model_v3 import (
    LipSpeakNetV3,
    count_parameters
)

from lipspeak.dataloader_v3 import (
    create_dataloaders_v3
)

from lipspeak.loss_v3 import (
    LipSpeakMultiTaskLoss
)

from lipspeak.position_tokenizer import (
    GRIDPositionTokenizer
)

from lipspeak.decoder import (
    GreedyCTCDecoder,
    calculate_metrics
)


def select_device():

    if torch.cuda.is_available():

        return torch.device("cuda")

    if torch.backends.mps.is_available():

        return torch.device("mps")

    return torch.device("cpu")


def synchronize(device):

    if device.type == "mps":

        torch.mps.synchronize()

    elif device.type == "cuda":

        torch.cuda.synchronize()


def gradient_norm(parameters):

    total = 0.0

    for parameter in parameters:

        if parameter.grad is not None:

            total += float(

                parameter.grad.detach()
                .float()
                .norm()
                .cpu()
            ) ** 2

    return total ** 0.5


def main():

    torch.manual_seed(42)

    device = select_device()

    print("Device:", device)

    train_loader, validation_loader = (
        create_dataloaders_v3(

            batch_size=4,

            num_workers=0,

            augmentation="none"
        )
    )

    batch = next(iter(train_loader))

    videos = batch["videos"].to(device)

    targets = batch["targets"]

    input_lengths = batch["input_lengths"]

    target_lengths = batch["target_lengths"]

    position_targets = batch[
        "position_targets"
    ].to(device)

    model = LipSpeakNetV3()

    pretrained_epoch = model.load_pretrained_v2(

        "models/v3/pretrained/v2_epoch32.pt"
    )

    model.to(device)

    # Verify preservation of the V2 CTC output.

    model.eval()

    with torch.no_grad():

        original_logits = model.backbone(
            videos
        )

        v3_outputs = model(videos)

        difference = float(

            (
                original_logits

                - v3_outputs["ctc_logits"]
            )

            .abs()

            .max()

            .cpu()
        )

    print(
        "\nV2/V3 CTC maximum difference:",
        difference
    )

    assert torch.allclose(

        original_logits,

        v3_outputs["ctc_logits"],

        atol=1e-5,

        rtol=1e-5
    )

    print("Pretrained CTC preservation: PASSED")

    del original_logits
    del v3_outputs

    model.train()

    criterion = LipSpeakMultiTaskLoss(

        blank_id=0,

        ctc_device="auto",

        auxiliary_weight=0.5
    ).to(device)

    new_parameters = (

        list(
            model.temporal_attention.parameters()
        )

        + list(
            model.position_heads.parameters()
        )
    )

    optimizer = torch.optim.AdamW(

        [

            {

                "params":
                    model.backbone.parameters(),

                "lr": 3e-5
            },

            {

                "params": new_parameters,

                "lr": 3e-4
            }
        ],

        weight_decay=1e-4
    )

    optimizer.zero_grad(
        set_to_none=True
    )

    synchronize(device)

    start = time.perf_counter()

    outputs = model(videos)

    losses = criterion(

        outputs,

        targets,

        input_lengths,

        target_lengths,

        position_targets
    )

    synchronize(device)

    forward_seconds = (
        time.perf_counter() - start
    )

    loss = losses["loss"]

    if not torch.isfinite(loss):

        raise RuntimeError(
            "Non-finite multi-task loss."
        )

    start = time.perf_counter()

    loss.backward()

    synchronize(device)

    backward_seconds = (
        time.perf_counter() - start
    )

    backbone_grad = gradient_norm(
        model.backbone.parameters()
    )

    attention_grad = gradient_norm(
        model.temporal_attention.parameters()
    )

    head_gradients = [

        gradient_norm(head.parameters())

        for head in model.position_heads
    ]

    assert backbone_grad > 0

    assert attention_grad > 0

    assert all(
        value > 0
        for value in head_gradients
    )

    for parameter in model.parameters():

        if parameter.grad is not None:

            if not torch.isfinite(
                parameter.grad
            ).all():

                raise RuntimeError(
                    "Non-finite gradient detected."
                )

    attention = outputs["attention_weights"]

    assert torch.allclose(

        attention.sum(dim=-1),

        torch.ones(
            attention.shape[:2],
            device=device
        ),

        atol=1e-5
    )

    parameter_before = (

        model.position_heads[3][-1]

        .weight.detach().clone()
    )

    torch.nn.utils.clip_grad_norm_(

        model.parameters(),

        max_norm=5.0
    )

    optimizer.step()

    parameter_after = (

        model.position_heads[3][-1]

        .weight.detach()
    )

    parameter_change = float(

        (
            parameter_after
            - parameter_before
        ).abs().sum().cpu()
    )

    assert parameter_change > 0

    tokenizer = GRIDPositionTokenizer()

    predicted_positions = torch.stack(

        [

            logits.argmax(dim=-1)

            for logits in outputs[
                "position_logits"
            ]
        ],

        dim=1
    )

    position_accuracy = (

        predicted_positions

        .eq(position_targets)

        .float()

        .mean(dim=0)

        .detach()

        .cpu()

        .tolist()
    )

    position_predictions = [

        tokenizer.decode(labels)

        for labels in
        predicted_positions.cpu().tolist()
    ]

    decoder = GreedyCTCDecoder()

    ctc_predictions = decoder.decode(
        outputs["ctc_logits"].detach()
    )

    metrics = calculate_metrics(

        batch["transcripts"],

        ctc_predictions
    )

    summary = {

        "model": "LipSpeakNetV3",

        "device": str(device),

        "pretrained_epoch": pretrained_epoch,

        "batch_size": videos.shape[0],

        "input_shape": list(videos.shape),

        "ctc_output_shape": list(
            outputs["ctc_logits"].shape
        ),

        "position_output_shapes": [

            list(logits.shape)

            for logits in outputs[
                "position_logits"
            ]
        ],

        "attention_shape": list(
            attention.shape
        ),

        **count_parameters(model),

        "ctc_preservation_max_difference":
            difference,

        "total_loss":
            float(loss.detach().cpu()),

        "ctc_loss":
            float(
                losses["ctc_loss"]
                .detach().cpu()
            ),

        "auxiliary_loss":
            float(
                losses["auxiliary_loss"]
                .detach().cpu()
            ),

        "position_losses":

            losses["position_losses"]
            .detach().cpu().tolist(),

        "backbone_gradient_norm":
            backbone_grad,

        "attention_gradient_norm":
            attention_grad,

        "head_gradient_norms":
            head_gradients,

        "optimizer_parameter_change":
            parameter_change,

        "initial_position_accuracy":
            position_accuracy,

        "initial_ctc_metrics":
            metrics,

        "forward_seconds":
            forward_seconds,

        "backward_seconds":
            backward_seconds,

        "test_dataset_loaded": False,

        "validation_passed": True
    }

    print("\nEXAMPLE PREDICTIONS")

    for actual, ctc, position in zip(

        batch["transcripts"],

        ctc_predictions,

        position_predictions
    ):

        print("\nActual:  ", actual)

        print("CTC:     ", ctc)

        print("Position:", position)

    output_dir = Path(
        "reports/v3/model"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(

        output_dir / "model_summary.json",

        "w"

    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nV3 MODEL SUMMARY\n")

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nIntegrated V3 validation: PASSED")


if __name__ == "__main__":

    main()
