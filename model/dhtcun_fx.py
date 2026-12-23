# =====================================================================
# DHTCUN-FX : frequency-routed lightweight hybrid (for ablation studies)
#
# Plugs into the existing EDSR-style framework WITHOUT changing any file:
#   copy this file (and the small dhtcun_fx_s*.py preset files) into src/model/
#   and run with --model dhtcun_fx   (or --model dhtcun_fx_s1 ... s5)
#
# Ideas combined (each can be switched off for the ablation):
#   freq  : learnable frequency split (own idea) - constrained low-pass
#           (softmax-normalised depthwise kernel) ; high = x - low
#           high band -> window attention,  low band -> cheap large-kernel conv
#   share : attention-map sharing (ASID, AAAI 2025): inside each pair of blocks
#           the 1st block computes softmax(QK^T+B), the 2nd reuses it (only V)
#   plk   : ONE large depthwise kernel shared by all blocks (ESC, ICCV 2025)
#   csg   : channel-shared gate instead of ConvFFN (IST, TPAMI 2026)
# Kept from DHTCUN: ESA, U-shaped long skips, ESA+Conv1x1 after the body,
#                   Conv3x3 -> Conv3x3 -> PixelShuffle reconstruction.
#
# Configuration (no option.py change needed):
#   * width  : --n_feats (existing argument; recommended 60)
#   * scale  : --scale, range: --rgb_range (existing arguments)
#   * the rest: environment variable DHTCUN_FX, e.g. (Windows cmd)
#         set DHTCUN_FX=freq=1,share=1,plk=1,csg=1,blocks=4,heads=4,win=16
#     PowerShell:  $env:DHTCUN_FX="freq=1,share=1,plk=1,csg=1"
#     or simply use the preset files dhtcun_fx_s1 ... dhtcun_fx_s5.
#   Defaults (no env var): everything ON, blocks=4, heads=4, win=16, plk_k=13,
#   lpf_k=5, csg_ratio=1.6
# =====================================================================
import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULTS = dict(freq=1, share=1, plk=1, csg=1, blocks=4, heads=4, win=16,
                plk_k=13, lpf_k=5, csg_ratio=1.6)


def read_cfg(overrides=None):
    cfg = dict(DEFAULTS)
    env = os.environ.get('DHTCUN_FX', '').strip()
    if env:
        for item in env.split(','):
            if '=' in item:
                k, v = item.split('=', 1)
                k = k.strip()
                if k in cfg:
                    cfg[k] = type(DEFAULTS[k])(float(v)) if isinstance(DEFAULTS[k], int) else float(v)
    if overrides:
        cfg.update(overrides)
    return cfg


# ---------------------------------------------------------------- utils
class LayerNorm2d(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm = nn.LayerNorm(c)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()


class ESA(nn.Module):
    """Enhanced Spatial Attention (same form as the DHTCUN code, without unused conv_f)."""
    def __init__(self, c):
        super().__init__()
        f = max(c // 4, 8)
        self.conv1 = nn.Conv2d(c, f, 1)
        self.conv2 = nn.Conv2d(f, f, 3, stride=2, padding=0)
        self.conv3 = nn.Conv2d(f, f, 3, padding=1)
        self.conv4 = nn.Conv2d(f, c, 3, padding=1)

    def forward(self, x):
        c1_ = self.conv1(x)
        c1 = self.conv2(c1_)
        v = F.max_pool2d(c1, kernel_size=7, stride=3) if min(c1.shape[-2:]) >= 7 else c1
        c3 = F.relu(self.conv3(v), inplace=True)
        c3 = F.interpolate(c3, size=x.shape[-2:], mode='bilinear', align_corners=False)
        return x * torch.sigmoid(self.conv4(c3 + c1_))


# ------------------------------------------------- (freq) learnable split
class FreqSplit(nn.Module):
    """Learnable low-pass (per-channel depthwise kernel, softmax-normalised so it
    stays a true averaging filter: weights >= 0, sum = 1). high = x - low."""
    def __init__(self, c, k=5):
        super().__init__()
        self.k = k
        self.logits = nn.Parameter(torch.zeros(c, 1, k * k))   # init = box filter

    def forward(self, x):
        w = torch.softmax(self.logits, dim=-1).view(-1, 1, self.k, self.k)
        low = F.conv2d(F.pad(x, [self.k // 2] * 4, mode='reflect'), w, groups=x.shape[1])
        return low, x - low


# ---------------------------------------- window attention (+ map sharing)
def win_part(x, ws):                     # (B,C,H,W) -> (B*nW, ws*ws, C)
    B, C, H, W = x.shape
    x = x.view(B, C, H // ws, ws, W // ws, ws).permute(0, 2, 4, 3, 5, 1)
    return x.reshape(-1, ws * ws, C)


def win_rev(x, ws, B, H, W):             # (B*nW, ws*ws, C) -> (B,C,H,W)
    C = x.shape[-1]
    x = x.view(B, H // ws, W // ws, ws, ws, C).permute(0, 5, 1, 3, 2, 4)
    return x.reshape(B, C, H, W)


class WindowAttn(nn.Module):
    """Window MSA with relative position bias. If `compute_map` is False the block
    has no Q/K projections and reuses the attention map given to forward()."""
    def __init__(self, c, heads, ws, shift, compute_map=True):
        super().__init__()
        self.c, self.h, self.ws, self.shift = c, heads, ws, shift
        self.compute_map = compute_map
        self.scale = (c // heads) ** -0.5
        if compute_map:
            self.qk = nn.Conv2d(c, 2 * c, 1)
            self.rpb = nn.Parameter(torch.zeros(heads, (2 * ws - 1) ** 2))
            nn.init.trunc_normal_(self.rpb, std=.02)
            idx = torch.arange(ws * ws)
            qh, qw = idx // ws, idx % ws
            rel = (qh[:, None] - qh[None, :] + ws - 1) * (2 * ws - 1) + (qw[:, None] - qw[None, :] + ws - 1)
            self.register_buffer('rel_idx', rel, persistent=False)
        self.v = nn.Conv2d(c, c, 1)
        self.proj = nn.Conv2d(c, c, 1)
        self._mask = {}

    def _shift_mask(self, Hp, Wp, device):
        key = (Hp, Wp, str(device))
        if key not in self._mask:
            ws, s = self.ws, self.shift
            img = torch.zeros(1, 1, Hp, Wp, device=device)
            cnt = 0
            for hs in (slice(0, -ws), slice(-ws, -s), slice(-s, None)):
                for wsl in (slice(0, -ws), slice(-ws, -s), slice(-s, None)):
                    img[..., hs, wsl] = cnt
                    cnt += 1
            mw = win_part(img, ws).squeeze(-1)                         # (nW, N)
            m = mw[:, None, :] - mw[:, :, None]
            self._mask[key] = m.masked_fill(m != 0, -100.0).masked_fill(m == 0, 0.0)
        return self._mask[key]

    def forward(self, x, attn=None):
        B, C, H, W = x.shape
        ws = self.ws
        ph, pw = (ws - H % ws) % ws, (ws - W % ws) % ws
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode='reflect')
        Hp, Wp = x.shape[-2:]
        if self.shift:
            x = torch.roll(x, (-self.shift, -self.shift), dims=(2, 3))

        h, d, N = self.h, C // self.h, ws * ws
        v = win_part(self.v(x), ws).view(-1, N, h, d).transpose(1, 2)        # (BW,h,N,d)
        if self.compute_map:
            q, k = self.qk(x).chunk(2, dim=1)
            q = win_part(q, ws).view(-1, N, h, d).transpose(1, 2)
            k = win_part(k, ws).view(-1, N, h, d).transpose(1, 2)
            a = (q * self.scale) @ k.transpose(-2, -1)
            a = a + self.rpb[:, self.rel_idx.view(-1)].view(h, N, N).unsqueeze(0)
            if self.shift:
                m = self._shift_mask(Hp, Wp, x.device)
                nW = m.shape[0]
                a = a.view(-1, nW, h, N, N) + m[None, :, None]
                a = a.view(-1, h, N, N)
            attn = a.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(-1, N, C)
        out = win_rev(out, ws, B, Hp, Wp)
        if self.shift:
            out = torch.roll(out, (self.shift, self.shift), dims=(2, 3))
        out = self.proj(out[:, :, :H, :W].contiguous())
        return out, attn


# ------------------------------------------------------- feed-forward parts
class ConvFFN(nn.Module):
    def __init__(self, c, r=2):
        super().__init__()
        h = int(c * r)
        self.net = nn.Sequential(nn.Conv2d(c, h, 1), nn.Conv2d(h, h, 3, 1, 1, groups=h),
                                 nn.GELU(), nn.Conv2d(h, c, 1))

    def forward(self, x):
        return self.net(x)


class CSG(nn.Module):
    """Channel-shared gate (IST, TPAMI 2026), residual + norm handled by the block."""
    def __init__(self, c, r=1.6):
        super().__init__()
        h = int(round(c * r))
        self.proj_1 = nn.Conv2d(c, h, 1)
        self.pointwise = nn.Conv2d(h, h, 1)
        self.dw1 = nn.Conv2d(h, h, 5, padding=2, groups=h)
        self.dw2 = nn.Conv2d(h, h, 5, padding=2, groups=h)
        self.proj_2 = nn.Conv2d(h, c, 1)

    def forward(self, x):
        x = self.pointwise(F.gelu(self.proj_1(x)))
        return self.proj_2(self.dw1(x) * self.dw2(x))


# ------------------------------------------------------------------ block
class FXBlock(nn.Module):
    def __init__(self, c, cfg, shift, compute_map, shared_plk):
        super().__init__()
        self.cfg = cfg
        self.esa = ESA(c)
        self.norm1 = LayerNorm2d(c)
        self.split = FreqSplit(c, cfg['lpf_k']) if cfg['freq'] else None
        self.attn = WindowAttn(c, cfg['heads'], cfg['win'], shift, compute_map)
        self.use_plk = shared_plk is not None              # shared kernel lives in the network (passed in forward)
        self.plk_pad = int(cfg['plk_k']) // 2              # plain Python int (safe for jit/fvcore tracing)
        if not self.use_plk:
            self.local = nn.Conv2d(c, c, 3, 1, 1, groups=c)
        self.fuse = nn.Conv2d(c, c, 1)
        self.norm2 = LayerNorm2d(c)
        self.ffn = CSG(c, cfg['csg_ratio']) if cfg['csg'] else ConvFFN(c, 2)
        self.tail = nn.Conv2d(c, c, 3, 1, 1)

    def _conv_branch(self, x, plk):
        if self.use_plk:
            return F.conv2d(x, plk, padding=self.plk_pad, groups=plk.shape[0])
        return self.local(x)

    def forward(self, x, attn_map=None, plk=None):
        inp = x
        x = self.esa(x)
        y = self.norm1(x)
        if self.split is not None:
            low, high = self.split(y)
            a, attn_map = self.attn(high, attn_map)        # high band -> attention
            l = self._conv_branch(low, plk)                     # low band  -> cheap conv
        else:
            a, attn_map = self.attn(y, attn_map)
            l = self._conv_branch(y, plk)
        x = x + self.fuse(a + l)
        x = x + self.ffn(self.norm2(x))
        return self.tail(x) + inp, attn_map


# ---------------------------------------------------------------- network
class DHTCUN_FX(nn.Module):
    def __init__(self, scale=4, nf=60, cfg=None):
        super().__init__()
        cfg = cfg or read_cfg()
        self.cfg = cfg
        nb = int(cfg['blocks'])
        assert nf % cfg['heads'] == 0, 'n_feats (%d) must be divisible by heads (%d)' % (nf, cfg['heads'])
        self.fea_conv = nn.Conv2d(3, nf, 3, 1, 1)
        k = int(cfg['plk_k'])
        self.plk = nn.Parameter(torch.randn(nf, 1, k, k) * (1.0 / k)) if cfg['plk'] else None
        blocks = []
        for i in range(nb):
            pair = i // 2
            shift = (cfg['win'] // 2) if (pair % 2 == 1) else 0         # shifted windows every other pair
            compute_map = (not cfg['share']) or (i % 2 == 0)           # 2nd block of a pair reuses the map
            blocks.append(FXBlock(nf, cfg, shift, compute_map, self.plk))
        self.blocks = nn.ModuleList(blocks)
        n_skip = nb // 2
        self.skip_convs = nn.ModuleList([nn.Conv2d(nf, nf, 1) for _ in range(n_skip)])
        self.post_esa = ESA(nf)
        self.post_conv = nn.Conv2d(nf, nf, 1)
        self.recon1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.recon2 = nn.Conv2d(nf, 3 * scale ** 2, 3, 1, 1)
        self.ps = nn.PixelShuffle(scale)

    def forward(self, x):
        f0 = self.fea_conv(x)
        feats, h, amap = [], f0, None
        nb = len(self.blocks)
        for i, blk in enumerate(self.blocks):
            h, amap_new = blk(h, amap if (self.cfg['share'] and i % 2 == 1) else None, self.plk)
            amap = amap_new
            j = i - (nb - nb // 2)                    # U-shape: second half gets mirrored skips
            if j >= 0:
                h = self.skip_convs[j](h) + feats[nb // 2 - 1 - j]
            feats.append(h)
        out = self.post_conv(self.post_esa(h)) + f0
        return self.ps(self.recon2(self.recon1(out)))

    def set_scale(self, idx):
        pass


def make_model(args, parent=False, overrides=None):
    nf = getattr(args, 'n_feats', 60)
    cfg = read_cfg(overrides)
    net = DHTCUN_FX(scale=args.scale[0], nf=nf, cfg=cfg)
    n = sum(p.numel() for p in net.parameters())
    print('[dhtcun_fx] cfg=%s  n_feats=%d  params=%.1fK' % (cfg, nf, n / 1e3))
    return net
