import torch

from model import CNNBaseline


model = CNNBaseline(num_classes=3)

x = torch.randn(2, 1, 128, 128)

y = model(x)

print("=" * 60)

print("CNN Baseline")

print("=" * 60)

print("Input :", x.shape)

print("Output:", y.shape)

print(y)