# Ablation step 3: + attention-map sharing (ASID)
# usage: --model dhtcun_fx_s3   (needs dhtcun_fx.py in the same folder)
# blocks / heads / win can still be overridden with the DHTCUN_FX environment variable.
from model import dhtcun_fx as _fx


def make_model(args, parent=False):
    return _fx.make_model(args, parent, overrides={'freq': 1, 'share': 1, 'plk': 0, 'csg': 0})
