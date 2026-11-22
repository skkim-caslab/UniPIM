"""Shared plotting style for the UniPIM figures.

Import at the top of each figure script:

    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from style import apply_style, COLORS

The save helpers write <name>.png and <name>.pdf into the directory of the
script being run, unless an explicit out_dir is given.
"""
import os
import sys
import matplotlib

from paths import DATA  # noqa: F401  (re-exported for the figure scripts)


def _script_dir():
    """Directory of the running figure script (also under make_all.py's runpy)."""
    main = sys.modules.get("__main__")
    f = getattr(main, "__file__", None)
    return os.path.dirname(os.path.abspath(f)) if f else os.getcwd()

# ---------------------------------------------------------------------------
# Consistent palette (aligned with the existing fig3/fig8 scripts)
# ---------------------------------------------------------------------------
COLORS = {
    # formats
    "dense":     "#4B5563",
    "csr":       "#7FA88B",
    "coo":       "#3E6B54",
    # pSyncPIM: COO with submatrix-local coordinates, so it sits
    # between csr and coo -- give it a tint of the coo family
    "psync":     "#6FA588",
    "block":     "#5B6C8F",   # UniPIM block-bitmap
    "elembitmap":"#B8860B",
    # semantic
    "value":     "#4B5563",
    "index":     "#88AA88",
    "zero":      "#E5E7EB",
    "compute":   "#D97706",
    "bitmap":    "#6688AA",
    # baselines
    "NPU":       "#1F2937",
    "GPU":       "#EF4444",
    "SIGMA":     "#F59E0B",
    "DensePIM":  "#9CA3AF",
    "SparsePIM": "#059669",
    "pSyncPIM":  "#10B981",
    "SpaceA":    "#D97706",
    "StackPIM":  "#374151",
}

# solid colors only -- no fill patterns (kept as empty strings so importers work)
HATCH = {"csr": "", "coo": "", "block": "", "elembitmap": ""}


def apply_style(base=18):
    matplotlib.rcParams["font.family"] = "serif"
    matplotlib.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
    matplotlib.rcParams["mathtext.fontset"] = "stix"
    matplotlib.rcParams["font.size"] = base
    matplotlib.rcParams["axes.titlesize"] = base + 2
    matplotlib.rcParams["axes.labelsize"] = base        # = ticks + 2
    matplotlib.rcParams["xtick.labelsize"] = base - 2
    matplotlib.rcParams["ytick.labelsize"] = base - 2
    matplotlib.rcParams["legend.fontsize"] = base - 2
    matplotlib.rcParams["lines.linewidth"] = 2.0
    matplotlib.rcParams["axes.linewidth"] = 0.9
    matplotlib.rcParams["grid.color"] = "#D9D9D9"
    matplotlib.rcParams["grid.linestyle"] = "-"
    matplotlib.rcParams["grid.linewidth"] = 0.7
    matplotlib.rcParams["xtick.major.width"] = 0.9
    matplotlib.rcParams["ytick.major.width"] = 0.9
    matplotlib.rcParams["patch.edgecolor"] = "#333333"''
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42


# ---------------------------------------------------------------------------
# Shared figure conventions (unify legends / clipped bars across all figures)
# ---------------------------------------------------------------------------
LEGEND_FONTSIZE = 16        # every figure's legend uses this
PANEL_TITLE_FONTSIZE = 18   # (a)/(b) subtitles match the axis-label size
CLIP_LABEL_FONTSIZE = 12     # white value printed inside a clipped bar

# ---------------------------------------------------------------------------
# Shared single-column layout.
# Every column figure is authored on the same canvas width and printed at
# width=\linewidth (~3.5 in), a 0.36x shrink. COL_BASE is chosen so tick
# text lands near 8 pt on the page; the margin fractions are shared so the
# outer axes edges line up across stacked figures.
# ---------------------------------------------------------------------------
COL_W = 9.69                # in; canvas width of every column figure
COL_F_LEFT = 0.088          # left spine of the leftmost panel, page fraction
COL_F_RIGHT = 0.965         # right spine of the rightmost panel; the gap to
                            # the page edge holds half of a last tick label
COL_BASE = 22               # apply_style base: ~7.9 pt labels / 7.2 pt ticks


def panel_captions(fig, items, gap_pt=10, fontsize=None):
    """Draw the (a)/(b) panel captions on one baseline under every panel.

    Carrying the caption inside the xlabel ties it to the axis name, so a panel
    with a taller tick block (rotated categories) drags the other panel's axis
    name down with its caption. Kept separate, each axis name stays against its
    own axis and only the captions are aligned. Call after tight_layout --
    reserve room for them with tight_layout(rect=...).

    items: sequence of (ax, caption text).
    """
    fig.subplots_adjust(left=COL_F_LEFT, right=COL_F_RIGHT)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    if fontsize is None:
        fontsize = matplotlib.rcParams["axes.labelsize"]

    # baseline: under the lowest panel, ticks and axis name included
    ybot = min(inv.transform((0, ax.get_tightbbox(r).y0))[1] for ax, _ in items)
    y = ybot - gap_pt / (fig.get_size_inches()[1] * 72.0)

    margin = 0.005                       # page fraction kept clear at each edge
    out = []
    for ax, text in items:
        p = ax.get_position()
        t = fig.text(0.5 * (p.x0 + p.x1), y, text, ha="center", va="top",
                     fontsize=fontsize)
        # a caption centred on a panel at the page edge can run off it
        bb = t.get_window_extent(fig.canvas.get_renderer())
        (fx0, _), (fx1, _) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y0)])
        half = 0.5 * (fx1 - fx0)
        if 2 * (half + margin) <= 1.0:
            cx = min(max(0.5 * (fx0 + fx1), half + margin), 1.0 - half - margin)
            t.set_x(cx)
        out.append(t)
    return out


def align_panel_labels(fig, axes):
    """Pin the panel xlabels of `axes` to one height and keep each on the page.

    Panels sit over tick blocks of different heights (rotated categories vs
    plain numbers), so tight_layout leaves their (a)/(b) titles at different
    heights; they are pinned to the lower of the two, which keeps each clear
    of its own ticks. A title centred on a panel near the page edge can also
    run past it, so it is nudged back inside. Layout only -- the label text is
    never touched. Call after tight_layout, before saving.
    """
    # measure against the geometry the figure is actually saved with: the
    # labels are pinned in figure space and do not follow a later margin change
    fig.subplots_adjust(left=COL_F_LEFT, right=COL_F_RIGHT)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    boxes = [(ax, ax.xaxis.label.get_window_extent(r)) for ax in axes]
    ytop = min(b.y1 for _, b in boxes)   # xlabel is va="top": y1 is its anchor
    margin = 0.005                       # page fraction kept clear at each edge
    for ax, b in boxes:
        (fx0, _), (fx1, _) = inv.transform([(b.x0, b.y0), (b.x1, b.y0)])
        (_, fy) = inv.transform((b.x0, ytop))
        half = 0.5 * (fx1 - fx0)
        cx = 0.5 * (fx0 + fx1)
        if 2 * (half + margin) <= 1.0:   # only if the label can fit at all
            cx = min(max(cx, half + margin), 1.0 - half - margin)
        ax.xaxis.set_label_coords(cx, fy, transform=fig.transFigure)


# Every graph's plot box renders at the same height on the page: the height of
# the Fig. 12 panels (EVAL_H x (0.96 - 0.33) in at 0.325 of the 516 pt text
# width), 45.25 pt. A column figure prints at LINEWIDTH_PT / COL_W of its canvas,
# so its plot row is AXES_H_PT * COL_W / LINEWIDTH_PT = 1.740 in on the canvas
# (sub-figure panels are authored at the same scale, see sub_width).
AXES_H_PT = 45.25
LINEWIDTH_PT = 252.0


def normalize_axes_height(fig, target_in=None):
    """Resize the canvas so the row of plot boxes is target_in tall, keeping the
    space above and below the row (legends, tick labels, panel tags) at its
    size in inches. Figure-level legends and texts keep their inch offsets.
    Returns the change in canvas height (in)."""
    if target_in is None:
        target_in = AXES_H_PT * COL_W / LINEWIDTH_PT
    W, H = fig.get_size_inches()
    data = [ax for ax in fig.axes if ax.axison and ax.get_visible()]
    if not data:
        return 0.0
    y0 = min(ax.get_position().y0 for ax in data) * H
    y1 = max(ax.get_position().y1 for ax in data) * H
    cur = y1 - y0
    if cur <= 0 or abs(cur - target_in) < 1e-4:
        return 0.0
    d = target_in - cur

    def m(y):                                   # old inches -> new inches
        if y <= y0 + 1e-9:
            return y
        if y >= y1 - 1e-9:
            return y + d
        return y0 + (y - y0) * target_in / cur

    dpi = fig.dpi
    pos = [(ax, ax.get_position()) for ax in fig.axes]
    legs = []
    for leg in fig.legends:
        bb = leg.get_bbox_to_anchor()           # display units at the old size
        legs.append((leg, bb.x0 / (W * dpi), bb.y0 / dpi, bb.width / (W * dpi), bb.height / dpi))
    texts = [(t, t.get_position()) for t in fig.texts if t.get_transform() == fig.transFigure]
    newH = H + d
    fig.set_size_inches(W, newH, forward=True)
    for ax, b in pos:
        ny0, ny1 = m(b.y0 * H) / newH, m(b.y1 * H) / newH
        ax.set_position([b.x0, ny0, b.width, ny1 - ny0])
    for leg, x, y_in, w, h_in in legs:
        leg.set_bbox_to_anchor((x, m(y_in) / newH, w, h_in / newH), transform=fig.transFigure)
    for t, (x, y) in texts:
        t.set_position((x, m(y * H) / newH))
    return d


def save_column_fig(fig, name, out_dir=None, dpi=300, width=None,
                    f_left=None, f_right=None, height=None, normalize=True):
    """Pin the outer axes edges to the shared column fractions and save
    <name>.png/.pdf, cropping vertically only (the page keeps the full
    [0, width] so the pinned fractions survive).

    Pass `height` to fix the vertical crop to [0, height] as well: panels of
    one row then come out the same size, so their plot boxes -- and the
    subcaptions under them -- line up rather than drifting with whatever ink
    each panel happens to carry above or below its axes.
    """
    from matplotlib.transforms import Bbox
    width = COL_W if width is None else width
    f_left = COL_F_LEFT if f_left is None else f_left
    f_right = COL_F_RIGHT if f_right is None else f_right
    if fig.axes:
        fig.subplots_adjust(left=f_left, right=f_right)
    if normalize:
        d = normalize_axes_height(fig)
        if height is not None:
            height = height + d
    fig.canvas.draw()
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    if tb.x0 < 0 or tb.x1 > width:
        print(f"WARNING: {name}: ink spans [{tb.x0:.3f}, {tb.x1:.3f}] in -- "
              f"clipped at the page edge")
    pad = matplotlib.rcParams["savefig.pad_inches"]
    if height is not None:
        if tb.y0 < -1e-3 or tb.y1 > height + 1e-3:
            print(f"WARNING: {name}: ink spans y[{tb.y0:.2f}, {tb.y1:.2f}] in "
                  f"-- outside the {height} in canvas")
        bbox = Bbox([[0.0, 0.0], [width, height]])
    else:
        bbox = Bbox([[0.0, tb.y0 - pad], [width, tb.y1 + pad]])
    out_dir = out_dir or _script_dir()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), dpi=dpi,
                    bbox_inches=bbox)


# ---------------------------------------------------------------------------
# Panels inside a row of subfigures.
# A panel drawn at width=\linewidth inside {subfigure}{f\linewidth} prints at f
# of the column, so authoring it at f*COL_W leaves the shrink -- and with it the
# type size -- identical to a full-width column figure. Margins are held in
# INCHES rather than as fractions, so a narrow panel and a wide one leave the
# same room for their tick labels and the outer spines of the row land on the
# same column positions a full-width figure uses.
# ---------------------------------------------------------------------------
COL_M_LEFT = COL_F_LEFT * COL_W                 # in
COL_M_RIGHT = (1.0 - COL_F_RIGHT) * COL_W       # in


def sub_width(frac):
    """Canvas width of a panel that prints at `frac` of the column."""
    return COL_W * frac


# ---------------------------------------------------------------------------
# Fig. 12 spans the page as a figure*, and its three panels are separate
# files. They line up only if each pins its axes to the same rectangle inside
# the same canvas: the bottom leaves room for the rotated category labels the
# breakdown panel carries, the left for the widest y-axis label of the row.
# ---------------------------------------------------------------------------
# Five panels across the page since Figs. eval and ablation were merged
#: each prints at ~0.196 of the text width, so the canvas
# narrows from 4.2 to 2.59 in at the same print scale (fonts unchanged); the
# left margin is what the widest y label and ticks need (0.55 in), the right one
# leaves room for a last x tick (0.12 in), so the plot boxes fill the row.
EVAL_W, EVAL_H = 2.59, 1.8
EVAL_RECT = dict(left=0.212, right=0.954, top=0.96, bottom=0.33)


def save_eval_panel(fig, name, out_dir=None, dpi=300):
    """Save one Fig. 12 panel on the shared canvas and axes rectangle, so all
    three panels of the row come out with identical plot boxes."""
    from matplotlib.transforms import Bbox
    fig.subplots_adjust(**EVAL_RECT)
    fig.canvas.draw()
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    if (tb.x0 < -1e-3 or tb.x1 > EVAL_W + 1e-3
            or tb.y0 < -1e-3 or tb.y1 > EVAL_H + 1e-3):
        print(f"WARNING: {name}: ink spans x[{tb.x0:.2f},{tb.x1:.2f}] "
              f"y[{tb.y0:.2f},{tb.y1:.2f}] -- outside the "
              f"{EVAL_W}x{EVAL_H} in canvas")
    out_dir = out_dir or _script_dir()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), dpi=dpi,
                    bbox_inches=Bbox([[0.0, 0.0], [EVAL_W, EVAL_H]]))


# Panels of one row carry different tick blocks -- rotated categories under one,
# a numeric axis and an x label under another -- so left to themselves their plot
# boxes end up different heights. Pinning the same top and bottom across the row
# levels them.
SUB_TOP, SUB_BOTTOM = 0.96, 0.27


def save_sub_fig(fig, name, frac, out_dir=None, dpi=300, level=False):
    """Save one panel of a subfigure row, at the shared margins and scale.

    level=True also pins the top and bottom to SUB_TOP/SUB_BOTTOM, so every
    panel of the row comes out with the same plot-box height.
    """
    w = sub_width(frac)
    h = None
    if level:
        fig.subplots_adjust(top=SUB_TOP, bottom=SUB_BOTTOM)
        h = fig.get_size_inches()[1]     # keep the whole canvas, so the row
                                         # shares one image height
    save_column_fig(fig, name, out_dir=out_dir, dpi=dpi, width=w, height=h,
                    f_left=COL_M_LEFT / w, f_right=1.0 - COL_M_RIGHT / w)


def top_legend(fig, handles=None, labels=None, ax=None, ncol=None, y=1.02):
    """Place ONE horizontal legend above the plotting area, frameless, with a
    consistent font. Pass explicit handles/labels, or an ax to harvest from.

    Returns the legend so callers can tweak if needed.
    """
    if handles is None:
        src = ax if ax is not None else (fig.axes[0] if fig.axes else None)
        handles, labels = src.get_legend_handles_labels()
    if ncol is None:
        ncol = max(1, len(labels))
    return fig.legend(handles, labels, loc="upper center",
                      bbox_to_anchor=(0.5, y), ncol=ncol, frameon=False,
                      fontsize=LEGEND_FONTSIZE, columnspacing=1.3,
                      handlelength=1.6, handletextpad=0.5)


def label_color(bg):
    """Black or white, whichever contrasts with the bar color `bg`."""
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(bg)
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.55 else "black"


def clipped_bar(ax, x, value, cap, width, color, *, fmt=None, **bar_kw):
    """Draw a bar whose true `value` exceeds `cap`: fill to `cap` and print the
    value inside the bar top, in black or white per the bar's luminance. Bars
    within range are drawn normally with no text.

    fmt(value)->str controls the label; default is a compact number.
    """
    h = min(value, cap)
    bar = ax.bar(x, h, width, color=color, **bar_kw)
    if value > cap:
        if fmt is None:
            if value >= 1000:
                exp = len(str(int(value))) - 1
                s = f"{value/10**exp:.0f}e{exp}"
            else:
                s = f"{value:.0f}"
        else:
            s = fmt(value)
        ax.text(x, cap * 0.97, s, ha="center", va="top", rotation=90,
                fontsize=CLIP_LABEL_FONTSIZE, color=label_color(color),
                fontweight="bold")
    return bar
