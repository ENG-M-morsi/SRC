# Ablation step 1: 4-block baseline (no frequency split, no sharing, local 3x3 dw conv, ConvFFN)
# usage: --model dhtcun_fx_s1   (needs dhtcun_fx.py in the same folder)
# blocks / heads / win can still be overridden with the DHTCUN_FX environment variable.
from model import dhtcun_fx as _fx


def make_model(args, parent=False):
    return _fx.make_model(args, parent, overrides={'freq': 0, 'share': 0, 'plk': 0, 'csg': 0})
