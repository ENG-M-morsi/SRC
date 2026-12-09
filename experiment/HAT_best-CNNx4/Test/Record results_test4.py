import re
import os
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.cell.rich_text import CellRichText, TextBlock
from openpyxl.cell.text import InlineFont

# --- Parse log.txt ---
log_file = os.path.join(os.path.dirname(__file__), "log.txt")

with open(log_file, "r", encoding="utf-8") as f:
    content = f.read()

# Extract total parameters
params_match = re.search(r"([\d,]+) total parameters", content)
total_params = params_match.group(1).replace(",", "") if params_match else "?"
params_k = f"{int(total_params) // 1000:,}K" if total_params != "?" else "?"

# Extract PSNR, SSIM and FLOPs for each dataset
datasets = ["Set5", "Set14", "B100", "Urban100", "Manga109"]
results = {}
scale_detected = None

for ds in datasets:
    pattern = rf"\[{ds} x(\d+)\]\s+Average PSNR:\s*([\d.]+) dB \| SSIM:\s*([\d.]+)"
    m = re.search(pattern, content)
    if m:
        results[ds] = {"psnr": float(m.group(2)), "ssim": float(m.group(3)), "flops": None}
        if scale_detected is None:
            scale_detected = int(m.group(1))

    flops_pattern = rf"\[{ds} x\d+\]\s+Average FLOPs per image:\s*([\d.]+)\s*G"
    fm = re.search(flops_pattern, content)
    if fm and ds in results:
        results[ds]["flops"] = float(fm.group(1))

# Extract model name
model_match = re.match(r"^(\w+)\(", content.strip())
model_name = model_match.group(1) if model_match else "Model"
if scale_detected:
    model_name = f"{model_name} x{scale_detected}"

# --- Build Excel ---
wb = Workbook()
ws = wb.active
ws.title = "Results"

# Colors
RED       = "FF0000"
BLACK     = "000000"
WHITE     = "FFFFFF"
GRAY_BG   = "D9D9D9"
HEADER_BG = "2F2F2F"

thin = Side(style="thin", color="000000")
border = Border(left=thin, right=thin, top=thin, bottom=thin)

def cell_style(cell, bold=False, font_color=BLACK, bg_color=None,
               h_align="center", v_align="center", font_size=10):
    cell.font = Font(name="Arial", bold=bold, color=font_color, size=font_size)
    cell.alignment = Alignment(horizontal=h_align, vertical=v_align, wrap_text=True)
    if bg_color:
        cell.fill = PatternFill("solid", fgColor=bg_color)
    cell.border = border

# PSNR (red) / SSIM (black) inside the same cell
def psnr_ssim_rich(psnr_text, ssim_text):
    red_font = InlineFont(rFont="Arial", sz=10, color=RED)
    black_font = InlineFont(rFont="Arial", sz=10, color=BLACK)
    return CellRichText(
        TextBlock(red_font, f"{psnr_text}/"),
        TextBlock(black_font, f"\n{ssim_text}"),
    )

# ---- Layout: Model | (PSNR/SSIM + FLOPs) x 5 datasets | (Average PSNR/SSIM + Average FLOPs)
groups = datasets + ["Average"]          # each group occupies 2 columns
total_cols = 1 + 2 * len(groups)

# Row 1 + Row 2: Model header (merged vertically)
for r in (1, 2):
    cell_style(ws.cell(row=r, column=1), bold=True, font_color=WHITE, bg_color=HEADER_BG)
ws.cell(row=1, column=1, value="Model")
ws.merge_cells(start_row=1, start_column=1, end_row=2, end_column=1)

# Row 1 + Row 2: group headers
for g_idx, g_name in enumerate(groups):
    c1 = 2 + 2 * g_idx          # PSNR/SSIM column
    c2 = c1 + 1                 # FLOPs column
    for c in (c1, c2):
        cell_style(ws.cell(row=1, column=c), bold=True, font_color=WHITE, bg_color=HEADER_BG)
    ws.cell(row=1, column=c1, value=g_name)
    ws.merge_cells(start_row=1, start_column=c1, end_row=1, end_column=c2)

    cell = ws.cell(row=2, column=c1, value="PSNR(dB)/\nSSIM")
    cell_style(cell, bold=True, font_color=RED, bg_color=HEADER_BG)
    cell = ws.cell(row=2, column=c2, value="Average\nFLOPs (G)")
    cell_style(cell, bold=True, font_color=WHITE, bg_color=HEADER_BG)

# Column widths
ws.column_dimensions["A"].width = 14
for c in range(2, total_cols + 1):
    ws.column_dimensions[get_column_letter(c)].width = 14

# ---- Compute averages ----
psnr_vals  = [results[ds]["psnr"] for ds in datasets if ds in results]
ssim_vals  = [results[ds]["ssim"] for ds in datasets if ds in results]
flops_vals = [results[ds]["flops"] for ds in datasets
              if ds in results and results[ds]["flops"] is not None]

avg_psnr  = sum(psnr_vals) / len(psnr_vals) if psnr_vals else None
avg_ssim  = sum(ssim_vals) / len(ssim_vals) if ssim_vals else None
avg_flops = sum(flops_vals) / len(flops_vals) if flops_vals else None

# ---- Row 3: Data ----
ws.cell(row=3, column=1, value=f"\n{params_k}")
cell_style(ws.cell(row=3, column=1), bold=True, font_color=BLACK, bg_color=GRAY_BG)

def write_pair(col, psnr, ssim, flops):
    # PSNR/SSIM cell
    if psnr is not None:
        val = psnr_ssim_rich(f"{psnr:.3f}", f"{ssim:.4f}")
    else:
        val = "N/A"
    cell = ws.cell(row=3, column=col, value=val)
    cell_style(cell, font_color=BLACK, bg_color=GRAY_BG)
    # FLOPs cell
    fval = f"{flops:.3f}" if flops is not None else "N/A"
    cell = ws.cell(row=3, column=col + 1, value=fval)
    cell_style(cell, font_color=BLACK, bg_color=GRAY_BG)

for g_idx, ds in enumerate(datasets):
    col = 2 + 2 * g_idx
    if ds in results:
        r = results[ds]
        write_pair(col, r["psnr"], r["ssim"], r["flops"])
    else:
        write_pair(col, None, None, None)

# Average group
write_pair(2 + 2 * len(datasets), avg_psnr, avg_ssim, avg_flops)

# Row heights
ws.row_dimensions[1].height = 20
ws.row_dimensions[2].height = 30
ws.row_dimensions[3].height = 35

output_path = os.path.join(os.path.dirname(__file__), "results_table.xlsx")
wb.save(output_path)
print(f"Saved: {output_path}")
print(f"Model: {model_name} | Params: {params_k} | Scale: x{scale_detected if scale_detected else '?'}")
for ds, v in results.items():
    print(f"  {ds}: PSNR={v['psnr']} | SSIM={v['ssim']} | FLOPs={v['flops']} G")
if avg_psnr is not None:
    print(f"  Average: PSNR={avg_psnr:.3f} | SSIM={avg_ssim:.4f}")
if avg_flops is not None:
    print(f"  Average FLOPs: {avg_flops:.3f} G")