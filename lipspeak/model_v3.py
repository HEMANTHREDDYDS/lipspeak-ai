
import torch
import torch.nn as nn

from lipspeak.model import LipSpeakNet

from lipspeak.temporal_attention import (
    PositionTemporalAttention
)


class LipSpeakNetV3(nn.Module):

    def __init__(
        self,
        vocab_size=28,
        cnn_channels=(32, 64, 96),
        feature_dim=256,
        lstm_hidden_size=128,
        lstm_layers=2,
        attention_dim=128,
        dropout=0.3,
        position_classes=(4, 4, 4, 25, 10, 4)
    ):

        super().__init__()

        self.position_classes = tuple(
            position_classes
        )

        self.backbone = LipSpeakNet(

            vocab_size=vocab_size,

            cnn_channels=cnn_channels,

            feature_dim=feature_dim,

            lstm_hidden_size=lstm_hidden_size,

            lstm_layers=lstm_layers,

            dropout=dropout
        )

        temporal_dim = lstm_hidden_size * 2

        self.temporal_attention = (
            PositionTemporalAttention(

                feature_dim=temporal_dim,

                attention_dim=attention_dim,

                num_positions=len(
                    self.position_classes
                )
            )
        )

        self.position_heads = nn.ModuleList([

            nn.Sequential(

                nn.LayerNorm(temporal_dim),

                nn.Linear(temporal_dim, 128),

                nn.ReLU(),

                nn.Dropout(dropout),

                nn.Linear(128, num_classes)
            )

            for num_classes in self.position_classes
        ])

        self.initialize_new_layers()

    def initialize_new_layers(self):

        for module in self.position_heads.modules():

            if isinstance(module, nn.Linear):

                nn.init.xavier_uniform_(
                    module.weight
                )

                if module.bias is not None:

                    nn.init.zeros_(
                        module.bias
                    )

    def load_pretrained_v2(self, checkpoint_path):

        # Only load your own trusted checkpoint.

        checkpoint = torch.load(

            checkpoint_path,

            map_location="cpu",

            weights_only=False
        )

        self.backbone.load_state_dict(

            checkpoint["model_state_dict"],

            strict=True
        )

        print(
            "Pretrained V2 checkpoint loaded."
        )

        print(
            "Checkpoint epoch:",
            checkpoint["epoch"]
        )

        return checkpoint["epoch"]

    def forward(self, videos):

        # Capture the existing BiLSTM features
        # without changing the original V2 model.

        lstm_modules = [

            module

            for module in self.backbone.modules()

            if isinstance(module, nn.LSTM)
        ]

        if len(lstm_modules) != 1:

            raise RuntimeError(
                "Expected exactly one backbone LSTM."
            )

        captured = {}

        def capture_features(module, inputs, output):

            captured["features"] = output[0]

        handle = lstm_modules[0].register_forward_hook(
            capture_features
        )

        try:

            ctc_logits = self.backbone(videos)

        finally:

            handle.remove()

        temporal_features = captured["features"]

        if temporal_features.shape[:2] != (
            ctc_logits.shape[:2]
        ):

            raise RuntimeError(
                "Unexpected temporal feature shape."
            )

        contexts, attention_weights = (
            self.temporal_attention(
                temporal_features
            )
        )

        position_logits = [

            head(contexts[:, index, :])

            for index, head in enumerate(
                self.position_heads
            )
        ]

        return {

            "ctc_logits": ctc_logits,

            "position_logits": position_logits,

            "attention_weights": attention_weights
        }


def count_parameters(model):

    return {

        "total_parameters": sum(
            p.numel()
            for p in model.parameters()
        ),

        "trainable_parameters": sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        ),

        "backbone_parameters": sum(
            p.numel()
            for p in model.backbone.parameters()
        ),

        "new_parameters": sum(
            p.numel()
            for name, p in model.named_parameters()
            if not name.startswith("backbone.")
        )
    }


def main():

    model = LipSpeakNetV3()

    model.load_pretrained_v2(
        "models/v3/pretrained/v2_epoch32.pt"
    )

    model.eval()

    videos = torch.randn(
        2, 1, 75, 64, 128
    )

    with torch.no_grad():

        outputs = model(videos)

    print("\nV3 MODEL OUTPUTS")

    print(
        "CTC logits:",
        outputs["ctc_logits"].shape
    )

    print(
        "Attention weights:",
        outputs["attention_weights"].shape
    )

    names = [

        "Command",

        "Colour",

        "Preposition",

        "Letter",

        "Digit",

        "Adverb"
    ]

    for name, logits in zip(
        names,
        outputs["position_logits"]
    ):

        print(name, logits.shape)

    print("\nMODEL PARAMETERS")

    for key, value in count_parameters(model).items():

        print(f"{key}: {value:,}")

    assert outputs["ctc_logits"].shape == (
        2, 75, 28
    )

    assert outputs["attention_weights"].shape == (
        2, 6, 75
    )

    print("\nLipSpeakNet V3: PASSED")


if __name__ == "__main__":

    main()
