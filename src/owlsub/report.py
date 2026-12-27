"""Short automatic PDF (3 pages, matplotlib). Only model-derived facts."""
import os
import textwrap
import numpy as np


def tile_stats(rgb):
    """Display filter statistics of an RGB uint8 tile: fraction background (near-white or low saturation) and fraction pen-ink-like
    (teal/green/blue hue with decent saturation). Used only to choose which tiles to DISPLAY; never touches risk or attribution."""
    x = rgb.astype(np.float32) / 255.0
    mx, mn = x.max(2), x.min(2)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    bg = ((mn > 0.86) | (sat < 0.08)).mean()
    d = np.maximum(mx - mn, 1e-6)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    hue = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60.0
    ink = ((hue >= 85) & (hue <= 255) & (sat > 0.30) & (mx > 0.25)).mean()
    return float(bg), float(ink)


BG_MAX, INK_MAX = 0.50, 0.03


def pick_tiles(order, read, n=8, max_scan=600):
    """First n tiles of `order` that are mostly tissue and free of pen ink. Returns [(index, tile image)]."""
    out = []
    for i in order[:max_scan]:
        t = read(int(i))
        bg, ink = tile_stats(np.asarray(t))
        if bg <= BG_MAX and ink <= INK_MAX:
            out.append((int(i), t))
            if len(out) == n:
                break
    return out


def write_report(path, *, case, risk, years, category, cal, model, heat, thumb, coords_enc, a, a_pi, a_mu, proto_of, pi, curve, fracs,
                 wsi_path, n_tiles, n_enc, timings, names=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from PIL import Image
    import openslide
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tw, th = thumb.size
    hm = np.asarray(Image.fromarray(heat).resize((tw, th), Image.NEAREST), np.float32) / 255.0
    base = np.asarray(thumb, np.float32) / 255.0
    col = plt.get_cmap("inferno")(hm)[..., :3]
    alpha = (hm > 0)[..., None] * (0.25 + 0.55 * hm[..., None])
    over = base * (1 - alpha) + col * alpha
    C = model.C
    # per-prototype summed attribution (tiles assigned to their most responsible prototype)
    S = np.array([a[proto_of == c].sum() for c in range(C)]); cnt = np.bincount(proto_of, minlength=C)
    if names:  # display: drop non-tissue terms from the static labels
        def _clean(v):
            parts = [q for q in str(v).split(" + ") if "pen" not in q and "glass" not in q]
            return " + ".join(parts) if parts else "mixed tissue"
        names = {c: _clean(names[c]) for c in range(model.C)}
    nm = (lambda c: f"{names[c]}" if names else "")
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.suptitle("OWL recurrence-risk report (automatic)", fontsize=15, y=0.975)
        ax = fig.add_axes([0.06, 0.835, 0.88, 0.115]); ax.axis("off")
        items = [f"Case: {case}", f"Predicted risk score (higher = earlier recurrence): {risk:.4f}",
                 f"Predicted time to biochemical recurrence: {years:.2f} years",
                 f"Risk category: {category.upper()} (tertiles of the training-set risk)",
                 f"Tissue tiles: {n_tiles} (1024 px level-0 = 512 px at 20x); encoded: {n_enc}",
                 "Model: frozen CONCH v1.5 tile features, 32 k-means prototypes, one-step EM composition (PANTHER style), "
                 "CLR(proportions) + PCA16(prototype means), ridge-Cox linear risk head.",
                 f"Calibration: {cal.get('status', '?')}"]
        txt = [w for it in items for w in (textwrap.wrap(it, 98, subsequent_indent="    ") or [""])]
        ax.text(0, 1, "\n".join(txt), va="top", fontsize=9, family="monospace", linespacing=1.35)
        a2 = fig.add_axes([0.04, 0.435, 0.92, 0.385]); a2.imshow(base); a2.set_title("Slide thumbnail", fontsize=10); a2.axis("off")
        a3 = fig.add_axes([0.04, 0.035, 0.92, 0.385]); a3.imshow(over); a3.set_title("Attribution: tile contribution to risk (warmer = raises the risk more)", fontsize=10); a3.axis("off")
        pdf.savefig(fig); plt.close(fig)

        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.05, 0.984, "Tiles that raise (top) and lower (bottom) the predicted risk", fontsize=11, weight="bold", va="center")
        fig.text(0.05, 0.968, "Display excludes background and pen-marking tiles.", fontsize=7.5, style="italic", va="center", color="#444444")
        s = openslide.OpenSlide(wsi_path)
        read = lambda i: s.read_region((int(coords_enc[i][0]), int(coords_enc[i][1])), 0, (1024, 1024)).convert("RGB").resize((256, 256))
        top = pick_tiles(np.argsort(-a), read); bot = pick_tiles(np.argsort(a), read)
        lab = lambda c: f"type {c} \u00b7 {names[c]}" if names else f"type {c}"
        for r, (sel, head) in enumerate(((top, "Raise the risk (highest contribution)"), (bot, "Lower the risk (most negative contribution)"))):
            fig.text(0.05, 0.942 - r * 0.35, head, fontsize=8.5, va="center", color="#b2182b" if r == 0 else "#2166ac")
            for j, (i, tile) in enumerate(sel):
                ax = fig.add_axes([0.05 + (j % 4) * 0.235, 0.775 - r * 0.35 - (j // 4) * 0.155, 0.22, 0.118])
                ax.imshow(tile); ax.axis("off")
                ax.set_title("\n".join(textwrap.wrap(lab(proto_of[i]), 36)) + f"\ncontrib {a[i]:+.4f}", fontsize=6.5, linespacing=1.15)
        ax = fig.add_axes([0.10, 0.085 if names else 0.07, 0.80, 0.115 if names else 0.14])
        o = np.argsort(-np.abs(S))[:12]
        ax.bar(range(len(o)), S[o], color=["#b2182b" if v > 0 else "#2166ac" for v in S[o]])
        ax.set_xticks(range(len(o))); ax.set_xticklabels([f"type {c}\n(n={cnt[c]})" + ("\n" + "\n".join(textwrap.wrap(nm(c), 13)) if names else "") for c in o], fontsize=5.5 if names else 7)
        ax.set_ylabel("sum of tile contributions"); ax.set_title("Prototypes with the largest summed contribution to risk (red raises, blue lowers)", fontsize=9)
        pdf.savefig(fig); plt.close(fig)

        fig = plt.figure(figsize=(8.27, 11.69))
        ax = fig.add_axes([0.10, 0.62, 0.80, 0.28])
        f100 = np.array(fracs) * 100
        for k, c in (("top", "#b2182b"), ("random", "#777777"), ("bottom", "#2166ac")):
            ax.plot(f100, [r[k] for r in curve], "o-", color=c, label={"top": "remove top-attribution tiles", "random": "remove random tiles", "bottom": "remove lowest-attribution tiles"}[k])
        ax.set_xlabel("% of tiles removed"); ax.set_ylabel("model risk score"); ax.legend(fontsize=8); ax.set_title("Perturbation check on this slide (exact model re-evaluation)", fontsize=10)
        fig.text(0.05, 0.54, "\n".join([
            "Method: tissue segmentation, 512-px tiles at 20x, frozen CONCH v1.5 tile encoder (from MahmoodLab/TITAN, CC-BY-NC-ND 4.0).",
            "Each tile is softly assigned to one of 32 prototypes (k-means on training tiles). The slide is summarized by the prototype",
            "proportions pi and responsibility-weighted prototype means mu (one EM step); the risk is a ridge-regularized Cox linear function",
            "of CLR(pi) and a 16-dim projection of mu. Because the head is linear, the effect of removing one tile is computed in closed form:",
            "attribution = responsibility x the prototype's coefficient on CLR(pi), plus the corresponding term through mu.",
            "The heatmap shows this per-tile contribution (min-max scaled to 1..255; 0 = no tissue tile). Positive = raises the risk.",
            "Prototype names (if shown): static tissue-type labels from a text-aligned model; explanation only, not used for the risk.",
            "Category thresholds are tertiles of the training-set risk. This is a research prediction; it is not a diagnosis.",
            f"Runtime: segmentation {timings.get('tiling', 0):.0f}s, encoding {timings.get('encode', 0):.0f}s, model {timings.get('model', 0):.1f}s."]),
            fontsize=7.5, va="top")
        pdf.savefig(fig); plt.close(fig)
