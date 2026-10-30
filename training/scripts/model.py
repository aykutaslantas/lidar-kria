"""
model.py - the person / not-person classifier. Small on purpose, and built ONLY from layers the Kria's DPU runs
(Conv2d, BatchNorm2d, ReLU, MaxPool2d, Linear), so Vitis AI can quantize it to 8 bit and compile it for the B4096.

Input:  (batch, 2, 48, 32)  the front-view picture of one cluster (frontview.py)
Output: (batch, 2)          logits: [not a person, person]   (softmax -> probabilities, on the ARM)
"""
import torch.nn as nn


class PersonNet(nn.Module):
    def __init__(self):
        super().__init__()
        def block(cin, cout):
            return [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
        self.features = nn.Sequential(
            *block(2, 16), nn.MaxPool2d(2),        # 48x32 -> 24x16
            *block(16, 32), nn.MaxPool2d(2),       # -> 12x8
            *block(32, 64), nn.MaxPool2d(2),       # -> 6x4
            *block(64, 64),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 6 * 4, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.classifier(self.features(x))
