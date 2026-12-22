# ASID-D8 variant (8 IDSG groups, ~0.9M params). Architecture and wrapper: see asid.py
# Use: --model asid_d8
# Official weights: ASID/train_logs/ASIDd8_X{2,3,4}_DIV2K/checkpoints/epoch0_ASID.pth
from .asid import _build, ASIDd8


def make_model(args, parent=False):
    return _build(args, ASIDd8)
