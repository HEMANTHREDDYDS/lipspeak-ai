
import torch
import torch.nn as nn


class Conv3DBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        dropout=0.1
    ):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv3d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False
            ),

            nn.BatchNorm3d(out_channels),

            nn.ReLU(inplace=True),

            nn.MaxPool3d(
                kernel_size=(1, 2, 2),
                stride=(1, 2, 2)
            ),

            nn.Dropout3d(dropout)
        )

    def forward(self, x):

        return self.block(x)


class LipSpeakNet(nn.Module):

    def __init__(
        self,
        vocab_size=28,
        cnn_channels=(32, 64, 96),
        feature_dim=256,
        lstm_hidden_size=128,
        lstm_layers=2,
        dropout=0.3
    ):

        super().__init__()

        c1, c2, c3 = cnn_channels

        self.vocab_size = vocab_size

        # Block 1
        self.conv1 = Conv3DBlock(
            in_channels=1,
            out_channels=c1,
            kernel_size=(3, 5, 5),
            stride=(1, 2, 2),
            padding=(1, 2, 2),
            dropout=0.1
        )

        # Block 2
        self.conv2 = Conv3DBlock(
            in_channels=c1,
            out_channels=c2,
            kernel_size=(3, 3, 3),
            stride=(1, 1, 1),
            padding=(1, 1, 1),
            dropout=0.15
        )

        # Block 3
        self.conv3 = Conv3DBlock(
            in_channels=c2,
            out_channels=c3,
            kernel_size=(3, 3, 3),
            stride=(1, 1, 1),
            padding=(1, 1, 1),
            dropout=0.2
        )

        # Preserve temporal dimension
        self.spatial_pool = nn.AdaptiveAvgPool3d(
            (None, 2, 4)
        )

        flattened_dim = c3 * 2 * 4

        self.projection = nn.Sequential(

            nn.Linear(
                flattened_dim,
                feature_dim
            ),

            nn.LayerNorm(feature_dim),

            nn.ReLU(),

            nn.Dropout(dropout)
        )

        # Bidirectional temporal modeling
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0
        )

        self.classifier = nn.Sequential(

            nn.LayerNorm(
                lstm_hidden_size * 2
            ),

            nn.Dropout(dropout),

            nn.Linear(
                lstm_hidden_size * 2,
                vocab_size
            )
        )

        self.initialize_weights()

    def initialize_weights(self):

        for module in self.modules():

            if isinstance(module, nn.Conv3d):

                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu"
                )

            elif isinstance(module, nn.BatchNorm3d):

                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

            elif isinstance(module, nn.Linear):

                nn.init.xavier_uniform_(
                    module.weight
                )

                if module.bias is not None:

                    nn.init.zeros_(module.bias)

            elif isinstance(module, nn.LSTM):

                for name, parameter in module.named_parameters():

                    if "weight_ih" in name:

                        nn.init.xavier_uniform_(
                            parameter
                        )

                    elif "weight_hh" in name:

                        for gate in parameter.chunk(4, dim=0):

                            nn.init.orthogonal_(gate)

                    elif "bias" in name:

                        nn.init.zeros_(parameter)

                        # Set forget gate bias
                        if "bias_ih" in name:

                            hidden = module.hidden_size

                            with torch.no_grad():

                                parameter[
                                    hidden:2 * hidden
                                ].fill_(1.0)

    def forward(self, x):

        # Input: (B, C, T, H, W)

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)

        x = self.spatial_pool(x)

        # (B, C, T, H, W)
        # -> (B, T, C, H, W)

        x = x.permute(
            0, 2, 1, 3, 4
        ).contiguous()

        batch, time, channels, height, width = x.shape

        # (B, T, C*H*W)
        x = x.reshape(
            batch,
            time,
            channels * height * width
        )

        # (B, T, feature_dim)
        x = self.projection(x)

        # (B, T, hidden_size*2)
        x, _ = self.lstm(x)

        # (B, T, vocab_size)
        logits = self.classifier(x)

        return logits


def count_parameters(model):

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return {
        "total_parameters": total,
        "trainable_parameters": trainable
    }


def main():

    model = LipSpeakNet()

    print("\n========== MODEL ARCHITECTURE ==========")

    print(model)

    print("\n========== PARAMETERS ==========")

    parameters = count_parameters(model)

    for name, value in parameters.items():

        print(f"{name}: {value:,}")

    model.eval()

    dummy = torch.randn(
        1, 1, 75, 64, 128
    )

    with torch.no_grad():

        output = model(dummy)

    print("\nInput shape:", dummy.shape)
    print("Output shape:", output.shape)

    assert output.shape == (1, 75, 28)

    print("\nModel architecture test: PASSED")


if __name__ == "__main__":

    main()
