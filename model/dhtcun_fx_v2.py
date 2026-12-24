# v2 step 4 (full): s5 + big windows + re-param + recursion x2
# usage: --model dhtcun_fx_v2   (needs dhtcun_fx.py in the same folder)
# blocks / heads / win / init can still be set with the DHTCUN_FX environment variable.
from model import dhtcun_fx as _fx


def make_model(args, parent=False):
    return _fx.make_model(args, parent, overrides={'freq': 1, 'share': 1, 'plk': 1, 'csg': 1, 'big': 1, 'rep': 1, 'recur': 2})
