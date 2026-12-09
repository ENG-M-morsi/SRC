"""
Compute FLOPs and parameters of any PyTorch model for a fixed-size input.
Install once:  pip install fvcore
Note: fvcore counts one multiply-add as 1 FLOP (same convention used in most SR papers).
"""
import torch
from fvcore.nn import FlopCountAnalysis

# ----------------- Settings -----------------
INPUT_H = 48
INPUT_W = 48
CHANNELS = 3
BATCH = 1
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# --------------------------------------------


def build_model():
    """Return the model instance. Edit ONLY this function for each model."""
    from model.dhtcun import HUTCN
    return HUTCN(upscale=4, nf=128)  # يجب تحديد قيمة nfs


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def main():
    model = build_model().to(DEVICE).eval()
    dummy = torch.randn(BATCH, CHANNELS, INPUT_H, INPUT_W, device=DEVICE)

    with torch.no_grad():
        flops_analysis = FlopCountAnalysis(model, dummy)
        flops_analysis.unsupported_ops_warnings(False)
        flops_analysis.uncalled_modules_warnings(False)
        total_flops = flops_analysis.total()

        # Sanity check: run the model once to report the output size
        out = model(dummy)
        out = out[0] if isinstance(out, (list, tuple)) else out

    print("=" * 50)
    print(f"Input size   : {tuple(dummy.shape)}")
    print(f"Output size  : {tuple(out.shape)}")
    print(f"Parameters   : {count_parameters(model):,} ({count_parameters(model) / 1e3:.1f}K)")
    print(f"FLOPs        : {total_flops:,.0f}")
    print(f"FLOPs (G)    : {total_flops / 1e9:.3f} G")
    print("=" * 50)


if __name__ == "__main__":
    main()