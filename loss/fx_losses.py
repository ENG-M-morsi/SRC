# loss/fx_losses.py - two extra losses for the existing loss system
#   FFT : L1 distance between the 2-D Fourier transforms of SR and HR
#         (penalises lost high frequencies: edges, text strokes, line art)
#   KD  : knowledge distillation - L1 distance between the student output and the
#         output of a frozen teacher (your trained DHTCUN, 2.54M) on the same LR input
#
# Enable them through --loss (after running apply_fx_loss_patch.py once), e.g.
#   --loss 1*L1+0.05*FFT
#   --loss 1*L1+0.05*FFT+0.5*KD
#
# KD needs the teacher, given with the environment variable FX_KD, e.g. (Windows cmd)
#   set FX_KD=module=dhtcun,n_feats=90,ckpt=D:/Mohamed Morsi/src/experiment/DHTCUN_x4/model/model_best.pt
#   module  = the file name in src/model of the teacher (without .py)
#   n_feats = the width the teacher was trained with (90 for your 2,538,230-parameter DHTCUN)
#   ckpt    = the teacher checkpoint
# The teacher is NOT a parameter of anything: it is not optimised and not saved in loss.pt.
import copy
import os
from importlib import import_module

import torch
import torch.nn as nn
import torch.nn.functional as F


class FFT(nn.Module):
    def __init__(self, args=None):
        super(FFT, self).__init__()

    def forward(self, sr, hr):
        fs = torch.fft.rfft2(sr.float(), norm='ortho')
        fh = torch.fft.rfft2(hr.float(), norm='ortho')
        return (fs - fh).abs().mean()


def _unwrap(sd):
    for key in ('params_ema', 'params', 'model_state_dict', 'state_dict', 'model'):
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
            sd = sd[key]
            break
    return {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}


class KD(nn.Module):
    def __init__(self, args):
        super(KD, self).__init__()
        spec = os.environ.get('FX_KD', '').strip()
        if not spec:
            raise RuntimeError('KD loss: set the environment variable FX_KD '
                               '(module=...,n_feats=...,ckpt=...) before training.')
        conf = {}
        for item in spec.split(','):
            k, v = item.split('=', 1)
            conf[k.strip()] = v.strip()
        targs = copy.copy(args)
        if 'n_feats' in conf:
            targs.n_feats = int(conf['n_feats'])
        teacher = import_module('model.' + conf['module']).make_model(targs)
        sd = _unwrap(torch.load(conf['ckpt'], map_location='cpu'))
        try:
            teacher.load_state_dict(sd, strict=True)
        except RuntimeError:
            sd = {k[6:] if k.startswith('model.') else k: v for k, v in sd.items()}
            teacher.load_state_dict(sd, strict=True)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        self._teacher = [teacher]          # a list: not registered, not saved, not optimised
        self._warned = False
        print('[KD] teacher model.%s loaded from %s (%d parameters)'
              % (conf['module'], conf['ckpt'], sum(p.numel() for p in teacher.parameters())))

    def forward(self, sr, hr):
        from model import dhtcun_fx
        x = dhtcun_fx.LAST_INPUT.get('x')
        if x is None or x.shape[0] != sr.shape[0]:
            if not self._warned:
                print('[KD] no matching LR input found (is the student dhtcun_fx?) - KD term = 0')
                self._warned = True
            return sr.sum() * 0.0
        t = self._teacher[0]
        if next(t.parameters()).device != x.device:
            t.to(x.device)
        with torch.no_grad():
            ts = t(x)
            if isinstance(ts, (list, tuple)):
                ts = ts[0]
        return F.l1_loss(sr, ts)
