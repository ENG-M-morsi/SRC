# =====================================================================
# FIWHN - "Efficient Image Super-Resolution With Feature Interaction
# Weighted Hybrid Network", Li et al., IEEE Transactions on Multimedia,
# vol. 27, 2025 (published online 24 Dec 2024).
# Source: https://github.com/IVIPLab/FIWHN  (model/FIWHNx2/3/4.py, common.py)
# The official per-scale networks are kept unchanged in fiwhn_x2/x3/x4.py.
# FIWHN works internally on [0,255] (MeanShift(255)); the wrapper converts
# from this framework's --rgb_range automatically.
# Official pretrained weights: FIWHN/experiments/model_best_x{2,3,4}.pt
# =====================================================================
import importlib
import torch.nn as nn
import torch.nn.functional as F


# =====================================================================
# Adapter for the EDSR-style framework (main.py / option.py / trainer.py)
# Use: --model fiwhn   (no other file in the project has to change)
# =====================================================================
def _unwrap_state(sd):
    """Accept BasicSR checkpoints (dict with 'params' / 'params_ema') or plain state_dicts."""
    if isinstance(sd, dict):
        for k in ('params_ema', 'params', 'state_dict', 'model'):
            if k in sd and isinstance(sd[k], dict):
                sd = sd[k]
                break
    return {(k[7:] if k.startswith('module.') else k): v for k, v in sd.items()}


class Wrapper(nn.Module):
    """Keeps the official network untouched (self.net) and:
       - converts the framework's rgb_range to the range the official model expects
       - loads official pretrained weights strictly (fails loudly on mismatch)"""
    def __init__(self, net, rgb_range, model_range, pad_mult=1, scale=1):
        super().__init__()
        self.net = net
        self.k = float(model_range) / float(rgb_range)
        self.pad_mult = pad_mult      # official test code pads the LR input to a multiple of this
        self.scale = scale

    def forward(self, x):
        h, w = x.shape[-2:]
        m = self.pad_mult
        ph, pw = (m - h % m) % m, (m - w % m) % m
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), 'reflect')
        y = self.net(x * self.k) / self.k if self.k != 1.0 else self.net(x)
        return y[..., :h * self.scale, :w * self.scale]

    def load_state_dict(self, state_dict, strict=True):
        sd = _unwrap_state(state_dict)
        if not any(k.startswith('net.') for k in sd):
            sd = {'net.' + k: v for k, v in sd.items()}
        skip = ('attn_mask', 'relative_position_index')
        sd = {k: v for k, v in sd.items() if not any(t in k for t in skip)}
        res = nn.Module.load_state_dict(self, sd, strict=False)
        missing = [m for m in res.missing_keys if not any(t in m for t in skip)]
        if missing or res.unexpected_keys:
            raise RuntimeError('Checkpoint mismatch.\nmissing: {}\nunexpected: {}'.format(
                missing[:10], res.unexpected_keys[:10]))
        print('[fiwhn] all weights loaded ({} tensors)'.format(len(sd)))
        res.missing_keys.clear()
        return res

    def set_scale(self, idx):
        pass


def make_model(args, parent=False):
    scale = args.scale[0]
    assert scale in (2, 3, 4), 'FIWHN is only released for x2, x3, x4'
    mod = importlib.import_module(__name__.rsplit('.', 1)[0] + '.fiwhn_x%d' % scale)
    return Wrapper(mod.MODEL(args), args.rgb_range, 255, pad_mult=1, scale=scale)
