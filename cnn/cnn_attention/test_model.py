import torch

from model import CNNAttention


print("=" * 60)
print("TESTING CNN + ATTENTION MODEL")
print("=" * 60)

model = CNNAttention(
    num_classes=3
)

print()
print(model)

x = torch.randn(
    4,
    1,
    128,
    128
)

print()
print("Input Shape :", x.shape)

with torch.no_grad():
    output = model(x)

print(
    "Output Shape:",
    output.shape
)

assert output.shape == (
    4,
    3
)

print()
print("Model Test PASSED")
print("=" * 60)