"""Compose Fig. 3 from two tool screenshots: (a) overview, group cards and matrix; (b) the history of one row.

Inputs are screenshots taken at device scale 2 from prototype/triage.html with the query
scenario=a&detector=r10&group=hit: the full page regions (overview, groups, matrix) with the
first matrix row outlined, and the history view of that row (row=s5-u0006-abrupt).
The pixel constants below assume a 1440-pixel-wide page captured at device scale 2.
Usage: python paper/compose_tool_figure.py MATRIX.png HISTORY.png
"""
import sys
from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent / "figures" / "fig_tool.png"
ACCENT = (15, 118, 110)          # the tool's own accent colour, used for the row outline
SPLIT, ROW_TOP, ROW_H = 680, 831, 11   # matrix screenshot: end of group cards, first row's top and height
WIDTH, GAP, RIGHT_W = 2664, 70, 1350   # composite width, gap for the arrow, width given to the history view


def main():
    matrix, history = (Image.open(p).convert("RGB") for p in sys.argv[1:3])
    font = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"), 44)

    # Step 1: split the matrix screenshot into the overview strip (full width) and the matrix itself.
    top = matrix.crop((0, 0, WIDTH, SPLIT))
    grid = matrix.crop((0, SPLIT, WIDTH, matrix.height))

    # Step 2: scale the matrix and the history to share the bottom row; the history sets its height.
    left_w = WIDTH - RIGHT_W - GAP
    s_grid, s_hist = left_w / grid.width, RIGHT_W / history.width
    grid = grid.resize((left_w, round(grid.height * s_grid)), Image.LANCZOS)
    history = history.resize((RIGHT_W, round(history.height * s_hist)), Image.LANCZOS)
    bottom_h = max(grid.height, history.height)

    # Step 3: paste everything onto one white canvas.
    canvas = Image.new("RGB", (WIDTH, SPLIT + 16 + bottom_h), "white")
    canvas.paste(top, (0, 0))
    y0 = SPLIT + 16
    canvas.paste(grid, (0, y0))
    canvas.paste(history, (left_w + GAP, y0))
    draw = ImageDraw.Draw(canvas)

    # Step 4: outline the clicked row more strongly and draw the arrow to its history.
    row_y = y0 + (ROW_TOP - SPLIT) * s_grid
    row_h = max(8, ROW_H * s_grid)
    draw.rectangle((4, row_y - 3, left_w - 4, row_y + row_h + 3), outline=ACCENT, width=5)
    ay = row_y + row_h / 2
    x1, x2 = left_w - 4, left_w + GAP + 6
    draw.line((x1, ay, x2 - 22, ay), fill=ACCENT, width=7)
    draw.polygon([(x2, ay), (x2 - 28, ay - 18), (x2 - 28, ay + 18)], fill=ACCENT)
    box = draw.textbbox((left_w - 330, row_y + row_h + 16), "click a row", font=font)
    draw.rectangle((box[0] - 12, box[1] - 8, box[2] + 12, box[3] + 8), fill="white", outline=ACCENT, width=3)
    draw.text((left_w - 330, row_y + row_h + 16), "click a row", fill=ACCENT, font=font)

    # Step 5: panel letters.
    draw.text((WIDTH - 110, SPLIT - 120), "(a)", fill="black", font=font)
    draw.text((WIDTH - 90, y0 + history.height - 60), "(b)", fill="black", font=font)
    OUT.parent.mkdir(exist_ok=True)
    canvas.save(OUT)
    print("saved", OUT, canvas.size)


if __name__ == "__main__":
    main()
