import torch

from model import ResNet18Model


print("=" * 60)
print("TESTING RESNET18 MODEL")
print("=" * 60)


model = ResNet18Model(
    num_classes=3
)


print()
print(model)


# ------------------------------------------------------------
# Dummy Log-Mel input
# ------------------------------------------------------------

x = torch.randn(
    4,
    1,
    128,
    128
)


print()
print(
    "Input Shape :",
    x.shape
)


# ------------------------------------------------------------
# Forward pass
# ------------------------------------------------------------

with torch.no_grad():

    output = model(x)


print(
    "Output Shape:",
    output.shape
)


# ------------------------------------------------------------
# Verify
# ------------------------------------------------------------

assert output.shape == (
    4,
    3
)


print()
print("Model Test PASSED")
print("=" * 60)