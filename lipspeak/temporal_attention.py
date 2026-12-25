
import torch
import torch.nn as nn


class PositionTemporalAttention(nn.Module):

    def __init__(
        self,
        feature_dim=256,
        attention_dim=128,
        num_positions=6
    ):

        super().__init__()

        self.num_positions = num_positions

        self.feature_projection = nn.Linear(
            feature_dim,
            attention_dim
        )

        self.position_queries = nn.Parameter(

            torch.empty(
                num_positions,
                attention_dim
            )
        )

        self.attention_score = nn.Linear(
            attention_dim,
            1,
            bias=False
        )

        nn.init.xavier_uniform_(
            self.position_queries
        )

    def forward(self, features):

        # features: [B, T, D]

        projected = self.feature_projection(
            features
        )

        # [B, 1, T, A]

        projected = projected.unsqueeze(1)

        # [1, 6, 1, A]

        queries = self.position_queries[
            None, :, None, :
        ]

        # Position-specific additive attention.

        energy = torch.tanh(
            projected + queries
        )

        scores = self.attention_score(
            energy
        ).squeeze(-1)

        # scores: [B, 6, T]

        attention_weights = torch.softmax(
            scores,
            dim=-1
        )

        # Weighted sum of temporal features.

        contexts = torch.bmm(

            attention_weights,

            features
        )

        # contexts: [B, 6, D]

        return contexts, attention_weights


def main():

    attention = PositionTemporalAttention()

    features = torch.randn(
        4, 75, 256
    )

    contexts, weights = attention(features)

    print("Input:", features.shape)

    print("Contexts:", contexts.shape)

    print("Attention:", weights.shape)

    print(
        "Attention sums:",
        weights.sum(dim=-1)
    )

    assert contexts.shape == (4, 6, 256)

    assert weights.shape == (4, 6, 75)

    assert torch.allclose(

        weights.sum(dim=-1),

        torch.ones(4, 6),

        atol=1e-6
    )

    print("\nTemporal attention: PASSED")


if __name__ == "__main__":

    main()
