"""A small CRNN for OCR.

The network is a convolutional feature extractor that shrinks the image to a
sequence of feature columns, followed by a bidirectional LSTM that models the
left to right context, and a linear layer that emits per timestep class logits
for CTC.

Input  : (batch, 1, H, W) grayscale images.
Output : (T, batch, num_classes) log_softmax ready for CTC.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class CRNN(nn.Module):
    def __init__(self, num_classes: int, img_height: int = 32, rnn_hidden: int = 128):
        super().__init__()
        if img_height % 16 != 0:
            raise ValueError("img_height must be divisible by 16")

        self.num_classes = num_classes

        # Convolutional backbone. Pooling reduces height to img_height/16 and
        # width by a factor of 4, leaving a sequence of feature columns.
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # H/2,  W/2

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # H/4,  W/4

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),  # H/8, W/4

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),  # H/16, W/4
        )

        # After the backbone the feature height collapses to img_height/16.
        self.feature_height = img_height // 16
        self.cnn_out_channels = 256
        rnn_input = self.cnn_out_channels * self.feature_height

        self.rnn = nn.LSTM(
            input_size=rnn_input,
            hidden_size=rnn_hidden,
            num_layers=2,
            bidirectional=True,
            batch_first=False,
        )
        self.classifier = nn.Linear(rnn_hidden * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return log probabilities shaped (T, batch, num_classes)."""
        feats = self.cnn(x)  # (B, C, H', W')
        b, c, h, w = feats.shape

        # collapse channel and height into one feature vector per width column
        feats = feats.permute(3, 0, 1, 2)  # (W', B, C, H')
        feats = feats.reshape(w, b, c * h)  # (T=W', B, C*H')

        rnn_out, _ = self.rnn(feats)  # (T, B, 2*hidden)
        logits = self.classifier(rnn_out)  # (T, B, num_classes)
        return logits.log_softmax(dim=2)

    def sequence_length(self, img_width: int) -> int:
        """The number of CTC timesteps produced for a given input width."""
        # only the two early MaxPool2d(2,2) layers shrink width, each by 2
        return img_width // 4
