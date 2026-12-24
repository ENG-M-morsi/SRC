# =====================================================================
# DHTCUN-FX v2 : frequency-routed lightweight hybrid
#
# Plugs into the existing EDSR-style framework WITHOUT changing any file:
#   copy this file and the preset files dhtcun_fx_*.py into src/model/
#   and run with --model dhtcun_fx   (or one of the presets)
#
# v1 ideas (unchanged, checkpoints of s1..s5 still load):
#   freq  : learnable frequency split (own idea), high -> attention, low -> conv
#   share : attention sharing inside each pair of blocks (ASID, AAAI 2025)
#   plk   : ONE large depthwise kernel shared by all blocks (ESC, ICCV 2025)
#   csg   : channel-shared gate instead of ConvFFN (IST, TPAMI 2026)
# v2 ideas (all add NO inference parameters, all OFF by default):
#   big   : 32x32 windows (ESC) computed with memory-efficient attention.
#           - no relative-position table (removes parameters),
#           - shifted windows without masks ("pad-shift": the 2nd window grid
#             is obtained by padding win/2 pixels at top/left),
#           - with share=1 the 2nd block of a pair re-uses the Q/K PROJECTION
#             of the 1st block (a 1024x1024 map cannot be stored per window).
#   rep   : re-parameterised edge-aware 3x3 convs (ECBSR / RepVGG). Training uses
#           3x3 + (1x1->3x3) + 1x1-Sobel-x + 1x1-Sobel-y + 1x1-Laplacian + identity,
#           always executed as ONE fused 3x3 conv. After training, fx_deploy.py
#           turns the checkpoint into plain convs -> inference params = rep=0 model.
#   recur : the stack of blocks is executed `recur` times with the SAME weights
#           (DRCN/DRRN): deeper network, same parameters, more FLOPs.
#   init  : path of a checkpoint to start from (e.g. the x2 model when training x4);
#           tensors whose shape differs (the upsampler) are skipped.
#
# Configuration (no option.py change needed):
#   width: --n_feats ; scale: --scale ; the rest: environment variable DHTCUN_FX
#     Windows cmd :  set DHTCUN_FX=big=1,rep=1,recur=2
#     PowerShell  :  $env:DHTCUN_FX="big=1,rep=1,recur=2"
#   or use the preset files (they fix the switches, DHTCUN_FX can still set
#   blocks/heads/win/init).
# =====================================================================
import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULTS = dict(freq=1, share=1, plk=1, csg=1, blocks=4, heads=4, win=16,
                plk_k=13, lpf_k=5, csg_ratio=1.6,
                big=0, rep=0, recur=1, init='')
STR_KEYS = ('init',)

# the last LR input seen in training (read by loss/fx_losses.py for distillation)
LAST_INPUT = {}


def read_cfg(overrides=None):
    cfg = dict(DEFAULTS)
    env = os.environ.get('DHTCUN_FX', '').strip()
    if env:
        for item in env.split(','):
            if '=' in item:
                k, v = item.split('=', 1)
                k, v = k.strip(), v.strip()
                if k not in cfg:
                    print('[dhtcun_fx] WARNING: unknown key in DHTCUN_FX ignored: %s' % k)
                elif k in STR_KEYS:
                    cfg[k] = v
                elif isinstance(DEFAULTS[k], int):
                    cfg[k] = int(float(v))
                else:
                    cfg[k] = float(v)
    if overrides:
        cfg.update(overrides)
    if cfg['big'] and cfg['win'] == DEFAULTS['win']:
        cfg['win'] = 32                      # big windows default to 32x32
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


# ------------------------------------------- (rep) edge-aware re-param conv
_SOBEL_X = [[1., 0., -1.], [2., 0., -2.], [1., 0., -1.]]
_SOBEL_Y = [[1., 2., 1.], [0., 0., 0.], [-1., -2., -1.]]
_LAPLACE = [[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]]


class RepConv3x3(nn.Module):
    """Edge-oriented re-parameterisable 3x3 conv (ECBSR-style).
    All branches are linear, so they are merged into ONE 3x3 kernel + bias and the
    layer is always executed as a single conv (training == inference exactly).
    Deploy form = nn.Conv2d(cin, cout, 3, padding=1): see fx_deploy.py."""
    def __init__(self, cin, cout, mid_mult=2):
        super().__init__()
        self.cin, self.cout = cin, cout
        mid = max(cout * mid_mult, 1)
        self.w3 = nn.Parameter(torch.empty(cout, cin, 3, 3))
        self.b3 = nn.Parameter(torch.zeros(cout))
        nn.init.kaiming_uniform_(self.w3, a=math.sqrt(5))
        # 1x1 -> 3x3 expand-squeeze branch
        self.w_e = nn.Parameter(torch.empty(mid, cin, 1, 1))
        self.b_e = nn.Parameter(torch.zeros(mid))
        self.w_s = nn.Parameter(torch.zeros(cout, mid, 3, 3))
        self.b_s = nn.Parameter(torch.zeros(cout))
        nn.init.kaiming_uniform_(self.w_e, a=math.sqrt(5))
        nn.init.normal_(self.w_s, std=1e-3)
        # 1x1 -> fixed edge filters (scaled per output channel)
        self.register_buffer('edges', torch.tensor([_SOBEL_X, _SOBEL_Y, _LAPLACE]), persistent=False)
        self.w_1 = nn.Parameter(torch.empty(3, cout, cin))
        nn.init.normal_(self.w_1, std=1e-3)
        self.scale = nn.Parameter(torch.full((3, cout), 1e-1))
        self.b_edge = nn.Parameter(torch.zeros(3, cout))
        self.identity = (cin == cout)

    def fused(self):
        W = self.w3
        B = self.b3
        # 1x1 -> 3x3
        W = W + torch.einsum('omkl,mi->oikl', self.w_s, self.w_e[:, :, 0, 0])
        B = B + self.b_s + torch.einsum('omkl,m->o', self.w_s, self.b_e)
        # 1x1 -> edge filter (edge kernels sum to 0, so only the extra bias remains)
        W = W + torch.einsum('eo,eoi,ekl->oikl', self.scale, self.w_1, self.edges)
        B = B + self.b_edge.sum(0)
        if self.identity:
            eye = torch.zeros_like(W)
            idx = torch.arange(self.cout, device=W.device)
            eye[idx, idx, 1, 1] = 1.0
            W = W + eye
        return W, B

    def forward(self, x):
        W, B = self.fused()
        return F.conv2d(x, W, B, padding=1)

    def deploy_params(self):
        return self.cout * self.cin * 9 + self.cout


def conv3x3(cin, cout, rep):
    return RepConv3x3(cin, cout) if rep else nn.Conv2d(cin, cout, 3, 1, 1)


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
    """v1 window MSA (win 16) with relative position bias and attention-MAP sharing."""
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

    def forward(self, x, attn=None, shared_qk=None):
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


def _pad(x, pads):
    l, r, t, b = pads
    mode = 'reflect' if (max(l, r) < x.shape[-1] and max(t, b) < x.shape[-2]) else 'replicate'
    return F.pad(x, pads, mode=mode)


class BigWindowAttn(nn.Module):
    """(big) 32x32 window MSA without position table and without masks.
    Shifted grid by padding (pad-shift). Uses memory-efficient SDPA when training /
    running normally, and an explicit (chunked) matmul path when traced, so that
    fvcore counts the attention FLOPs."""
    def __init__(self, c, heads, ws, shift, own_qk=True, chunk=64):
        super().__init__()
        self.c, self.h, self.ws, self.shift = c, heads, ws, shift
        self.d = c // heads
        self.dp = int(math.ceil(self.d / 8.0) * 8)        # head dim padded for fast kernels
        self.qk = nn.Conv2d(c, 2 * c, 1) if own_qk else None
        self.v = nn.Conv2d(c, c, 1)
        self.proj = nn.Conv2d(c, c, 1)
        self.chunk = chunk

    def _heads(self, t, ws):
        N = ws * ws
        t = win_part(t, ws).view(-1, N, self.h, self.d).transpose(1, 2)   # (BW,h,N,d)
        if self.dp != self.d:
            t = F.pad(t, (0, self.dp - self.d))
        return t

    def forward(self, x, attn=None, shared_qk=None):
        B, C, H, W = x.shape
        ws, s = self.ws, self.shift
        Hp = int(math.ceil((H + s) / ws) * ws)
        Wp = int(math.ceil((W + s) / ws) * ws)
        x = _pad(x, (s, Wp - W - s, s, Hp - H - s))
        qk_conv = self.qk if self.qk is not None else shared_qk
        q, k = qk_conv(x).chunk(2, dim=1)
        q, k, v = self._heads(q, ws), self._heads(k, ws), self._heads(self.v(x), ws)
        scale = self.d ** -0.5
        if torch.jit.is_tracing() or not hasattr(F, 'scaled_dot_product_attention'):
            outs = []
            for i in range(0, q.shape[0], self.chunk):
                a = (q[i:i + self.chunk] * scale) @ k[i:i + self.chunk].transpose(-2, -1)
                outs.append(a.softmax(dim=-1) @ v[i:i + self.chunk])
            o = torch.cat(outs, 0)
        else:
            try:
                o = F.scaled_dot_product_attention(q, k, v, scale=scale)
            except TypeError:                                   # torch < 2.1: no `scale`
                o = F.scaled_dot_product_attention(q * (scale * math.sqrt(self.dp)), k, v)
        o = o[..., :self.d].transpose(1, 2).reshape(-1, ws * ws, C)
        o = win_rev(o, ws, B, Hp, Wp)[:, :, s:s + H, s:s + W].contiguous()
        return self.proj(o), None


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
        if cfg['big']:
            self.attn = BigWindowAttn(c, cfg['heads'], cfg['win'], shift, own_qk=compute_map)
        else:
            self.attn = WindowAttn(c, cfg['heads'], cfg['win'], shift, compute_map)
        self.use_plk = shared_plk is not None              # shared kernel lives in the network (passed in forward)
        self.plk_pad = int(cfg['plk_k']) // 2              # plain Python int (safe for jit/fvcore tracing)
        if not self.use_plk:
            self.local = nn.Conv2d(c, c, 3, 1, 1, groups=c)
        self.fuse = nn.Conv2d(c, c, 1)
        self.norm2 = LayerNorm2d(c)
        self.ffn = CSG(c, cfg['csg_ratio']) if cfg['csg'] else ConvFFN(c, 2)
        self.tail = conv3x3(c, c, cfg['rep'])

    def _conv_branch(self, x, plk):
        if self.use_plk:
            return F.conv2d(x, plk, padding=self.plk_pad, groups=plk.shape[0])
        return self.local(x)

    def forward(self, x, attn_map=None, plk=None, shared_qk=None):
        inp = x
        x = self.esa(x)
        y = self.norm1(x)
        if self.split is not None:
            low, high = self.split(y)
            a, attn_map = self.attn(high, attn_map, shared_qk)   # high band -> attention
            l = self._conv_branch(low, plk)                       # low band  -> cheap conv
        else:
            a, attn_map = self.attn(y, attn_map, shared_qk)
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
        rep = cfg['rep']
        assert nf % cfg['heads'] == 0, 'n_feats (%d) must be divisible by heads (%d)' % (nf, cfg['heads'])
        self.fea_conv = conv3x3(3, nf, rep)
        k = int(cfg['plk_k'])
        self.plk = nn.Parameter(torch.randn(nf, 1, k, k) * (1.0 / k)) if cfg['plk'] else None
        blocks = []
        for i in range(nb):
            pair = i // 2
            shift = (cfg['win'] // 2) if (pair % 2 == 1) else 0         # shifted windows every other pair
            compute_map = (not cfg['share']) or (i % 2 == 0)           # 2nd block of a pair re-uses
            blocks.append(FXBlock(nf, cfg, shift, compute_map, self.plk))
        self.blocks = nn.ModuleList(blocks)
        n_skip = nb // 2
        self.skip_convs = nn.ModuleList([nn.Conv2d(nf, nf, 1) for _ in range(n_skip)])
        self.post_esa = ESA(nf)
        self.post_conv = nn.Conv2d(nf, nf, 1)
        self.recon1 = conv3x3(nf, nf, rep)
        self.recon2 = conv3x3(nf, 3 * scale ** 2, rep)
        self.ps = nn.PixelShuffle(scale)

    def _body(self, h):
        feats, amap = [], None
        nb = len(self.blocks)
        for i, blk in enumerate(self.blocks):
            second = self.cfg['share'] and i % 2 == 1
            shared_qk = self.blocks[i - 1].attn.qk if (second and self.cfg['big']) else None
            h, amap = blk(h, amap if second else None, self.plk, shared_qk)
            j = i - (nb - nb // 2)                    # U-shape: second half gets mirrored skips
            if j >= 0:
                h = self.skip_convs[j](h) + feats[nb // 2 - 1 - j]
            feats.append(h)
        return h

    def forward(self, x):
        if self.training:
            LAST_INPUT['x'] = x.detach()
        f0 = self.fea_conv(x)
        h = f0
        for _ in range(int(self.cfg['recur'])):       # same weights, executed `recur` times
            h = self._body(h)
        out = self.post_conv(self.post_esa(h)) + f0
        return self.ps(self.recon2(self.recon1(out)))

    def set_scale(self, idx):
        pass


def deploy_param_count(net):
    total = sum(p.numel() for p in net.parameters())
    for m in net.modules():
        if isinstance(m, RepConv3x3):
            total -= sum(p.numel() for p in m.parameters())
            total += m.deploy_params()
    return total


def _load_init(net, path):
    sd = torch.load(path, map_location='cpu')
    for key in ('params_ema', 'params', 'model_state_dict', 'state_dict', 'model'):
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
            sd = sd[key]
            break
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    own = net.state_dict()
    ok = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    skipped = [k for k in sd if k not in ok]
    missing = [k for k in own if k not in ok]
    net.load_state_dict(ok, strict=False)
    print('[dhtcun_fx] init from %s: loaded %d tensors, skipped %d (shape/name differs), '
          'left random %d: %s' % (path, len(ok), len(skipped), len(missing), missing[:6]))
    if len(ok) < 0.5 * len(own):
        raise RuntimeError('[dhtcun_fx] init checkpoint matches less than half of the model - '
                           'wrong file or different DHTCUN_FX settings?')


def make_model(args, parent=False, overrides=None):
    nf = getattr(args, 'n_feats', 60)
    cfg = read_cfg(overrides)
    net = DHTCUN_FX(scale=args.scale[0], nf=nf, cfg=cfg)
    if cfg['init']:
        _load_init(net, cfg['init'])
    n = sum(p.numel() for p in net.parameters())
    print('[dhtcun_fx] cfg=%s  n_feats=%d  params(train)=%.1fK  params(inference)=%.1fK'
          % (cfg, nf, n / 1e3, deploy_param_count(net) / 1e3))
    return net
