import torch

from model import EfficientNetB0Model


print("=" * 60)
print("TESTING EFFICIENTNET-B0 MODEL")
print("=" * 60)


model = EfficientNetB0Model(
    num_classes=3
)


print()
print(model)


# ============================================================
# DUMMY LOG-MEL INPUT
# ============================================================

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


# ============================================================
# FORWARD PASS
# ============================================================

with torch.no_grad():

    output = model(x)


print(
    "Output Shape:",
    output.shape
)


# ============================================================
# VERIFY
# ============================================================

assert output.shape == (
    4,
    3
)


print()
print("Model Test PASSED")
print("=" * 60)