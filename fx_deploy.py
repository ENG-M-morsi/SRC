# fx_deploy.py - turn a trained DHTCUN-FX checkpoint with rep=1 into its inference
# form (every RepConv3x3 becomes ONE plain 3x3 conv). The output is identical;
# only the parameter count changes (this is the number to report in the paper).
#
# usage (from the src folder):
#   python fx_deploy.py --preset v2 --scale 4 --n_feats 60 ^
#          --ckpt experiment/fx_v2x4/model/model_best.pt ^
#          --out  experiment/fx_v2x4/model/model_deploy.pt
# then test the deployed model with the SAME switches but rep=0, e.g. for preset v2:
#   set DHTCUN_FX=big=1,rep=0,recur=2
#   python main.py --model dhtcun_fx --pre_train experiment/fx_v2x4/model/model_deploy.pt --test_only ...
import argparse
import importlib
from types import SimpleNamespace

import torch

from model import dhtcun_fx as fx


def unwrap(sd):
    for key in ('params_ema', 'params', 'model_state_dict', 'state_dict', 'model'):
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
            sd = sd[key]
            break
    return {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--preset', default='', help='w32r / v2 / ... (empty = plain dhtcun_fx + DHTCUN_FX)')
    p.add_argument('--scale', type=int, default=4)
    p.add_argument('--n_feats', type=int, default=60)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()

    args = SimpleNamespace(scale=[a.scale], n_feats=a.n_feats)
    mod = importlib.import_module('model.dhtcun_fx' + ('_' + a.preset if a.preset else ''))
    net = mod.make_model(args).eval()
    net.load_state_dict(unwrap(torch.load(a.ckpt, map_location='cpu')), strict=True)
    if not net.cfg['rep']:
        print('this model has rep=0 - nothing to convert')
        return

    out = {}
    rep_names = {n for n, m in net.named_modules() if isinstance(m, fx.RepConv3x3)}
    with torch.no_grad():
        for n in rep_names:
            W, B = dict(net.named_modules())[n].fused()
            out[n + '.weight'], out[n + '.bias'] = W.clone(), B.clone()
        for k, v in net.state_dict().items():
            if not any(k.startswith(n + '.') for n in rep_names):
                out[k] = v.clone()

    cfg0 = dict(net.cfg, rep=0, init='')
    plain = fx.DHTCUN_FX(scale=a.scale, nf=a.n_feats, cfg=cfg0).eval()
    plain.load_state_dict(out, strict=True)
    x = torch.rand(1, 3, 48, 52)
    with torch.no_grad():
        diff = (net(x) - plain(x)).abs().max().item()
    torch.save(out, a.out)
    print('saved %s\n  params(train)=%d  params(inference)=%d  max |difference| = %.2e'
          % (a.out, sum(t.numel() for t in net.parameters()),
             sum(t.numel() for t in plain.parameters()), diff))
    print('  test it with DHTCUN_FX=%s' % ','.join('%s=%s' % (k, cfg0[k]) for k in
                                                    ('freq', 'share', 'plk', 'csg', 'big', 'rep', 'recur', 'blocks', 'heads', 'win')))


if __name__ == '__main__':
    main()
