#!/usr/bin/env python3
"""Build a balanced four-case orthogonal mosaic from preserved figures; no inference."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT.parent / "laptop_handoff" / "case_figures"
OUT = ROOT / "docs/paper" / "figures" / "qualitative_four_cases.png"

# One axial and one sagittal view for each tracer, from four different patients.
CASES = [
    ("FDG", "Axial", 0, "fdg_01682f60c3_03-11-2002-NA-PET-CT Ganzkoerper  primaer mit KM-03431.png"),
    ("FDG", "Sagittal", 2, "fdg_ca47fe5e7d_09-01-2003-NA-PET-CT Ganzkoerper  primaer mit KM-30672.png"),
    ("PSMA", "Axial", 0, "psma_ffcaa75377465b37_2018-03-04.png"),
    ("PSMA", "Sagittal", 2, "psma_2d05f0b0476364c0_2021-09-11.png"),
]

W, H = 1800, 2100
LEFT, TOP, GAP = 165, 175, 24
CELL_W, CELL_H = 515, 410
ROW_GAP = 34
BLUE, ORANGE = (0, 114, 178), (230, 159, 0)  # Okabe-Ito
canvas = Image.new("RGB", (W, H), "white")
draw = ImageDraw.Draw(canvas)
font_path = font_manager.findfont("DejaVu Sans")
font = ImageFont.truetype(font_path, 42)
header_small = ImageFont.truetype(font_path, 31)
small = ImageFont.truetype(font_path, 32)

headers = ["CT", "PET", "Reference and prediction"]
for col, header in enumerate(headers):
    x = LEFT + col * (CELL_W + GAP) + CELL_W // 2
    draw.text((x, 70), header, fill="black", font=font if col < 2 else header_small,
              anchor="mm")


def recolour_contours(image: Image.Image) -> Image.Image:
    """Replace red/green raster contours with a colourblind-safe blue/orange pair."""
    a = np.asarray(image).copy()
    red = (a[..., 0] > 145) & (a[..., 0] > 1.45 * a[..., 1]) & (a[..., 0] > 1.45 * a[..., 2])
    green = (a[..., 1] > 120) & (a[..., 1] > 1.35 * a[..., 0]) & (a[..., 1] > 1.35 * a[..., 2])
    a[green] = BLUE
    a[red] = ORANGE
    return Image.fromarray(a)


def longest_run(indices: np.ndarray) -> tuple[int, int]:
    """Return the longest consecutive run, ignoring isolated scanner-table lines."""
    if not len(indices):
        return 0, 0
    breaks = np.where(np.diff(indices) > 1)[0]
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks, len(indices) - 1]
    best = np.argmax(indices[ends] - indices[starts])
    return int(indices[starts[best]]), int(indices[ends[best]])


for row, (tracer, plane, source_row, filename) in enumerate(CASES):
    im = Image.open(SOURCE / filename).convert("RGB")
    w, h = im.size
    # Exact plot rectangles in the original 3 x 3 Matplotlib figure. Insets remove titles,
    # inter-panel whitespace and the visible seams that affected the earlier mosaic.
    xbounds = [(0.024, 0.316), (0.365, 0.657), (0.706, 0.998)]
    ybounds = [(0.076, 0.363), (0.395, 0.682), (0.713, 0.998)]
    y0f, y1f = ybounds[source_row]
    panels = [im.crop((int(x0*w), int(y0f*h), int(x1*w), int(y1f*h)))
              for x0, x1 in xbounds]

    # Use the CT panel to locate the anatomy, then apply the same crop to all modalities.
    ct = np.asarray(panels[0])
    tissue = np.max(ct, axis=2) > 22
    # Require substantial content along each row/column. Thin scanner-table traces and padding
    # seams are thereby excluded from the crop even when their pixels are bright.
    rows = np.where(tissue.sum(axis=1) > 0.12 * tissue.shape[1])[0]
    cols = np.where(tissue.sum(axis=0) > 0.12 * tissue.shape[0])[0]
    y0, y1 = longest_run(rows)
    x0, x1 = longest_run(cols)
    if y1 > y0 and x1 > x0:
        pad_x, pad_y = 12, 12
        box = (max(0, x0-pad_x), max(0, y0-pad_y),
               min(panels[0].width, x1+pad_x), min(panels[0].height, y1+pad_y))
        panels = [p.crop(box) for p in panels]
    # The first preserved rendering retained a short scanner-table trace above the anatomy.
    if row == 0:
        panels = [p.crop((0, min(15, p.height - 1), p.width, p.height)) for p in panels]
    panels[2] = recolour_contours(panels[2])

    y = TOP + row * (CELL_H + ROW_GAP)
    draw.multiline_text((28, y + CELL_H // 2), f"({chr(97 + row)})\n{tracer}\n{plane}",
                        fill="black", font=small, anchor="lm", spacing=4)
    for col, crop in enumerate(panels):
        crop.thumbnail((CELL_W, CELL_H), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (CELL_W, CELL_H), "black")
        tile.paste(crop, ((CELL_W-crop.width)//2, (CELL_H-crop.height)//2))
        canvas.paste(tile, (LEFT + col * (CELL_W + GAP), y))

# Common contour key.
legend_y = H - 78
draw.line((430, legend_y, 545, legend_y), fill=BLUE, width=10)
draw.text((565, legend_y), "manual reference", fill="black", font=small, anchor="lm")
draw.line((1020, legend_y, 1135, legend_y), fill=ORANGE, width=10)
draw.text((1155, legend_y), "fold 0 prediction", fill="black", font=small, anchor="lm")

OUT.parent.mkdir(parents=True, exist_ok=True)
canvas.save(OUT, dpi=(300, 300), optimize=True)
print(OUT)
