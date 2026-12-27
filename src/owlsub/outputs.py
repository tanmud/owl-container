"""Writers for the Grand Challenge output sockets (see submission/README interface notes; sources in agent_runs/submission_container_2026-10-28.md):
  /output/overall-survival-years.json                                    JSON number (float, years)
  /output/prostate-cancer-risk-classification.json                       JSON string "low"|"medium"|"high"
  /output/images/prostatectomy-overall-survival-attribution-heatmap/*.tif   uint8 multiresolution TIFF, spacing/size = tissue mask
  /output/pathology-report.pdf                                           <= 5 pages
"""
import json, os
import numpy as np
import tifffile


def write_json(path, content):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(json.dumps(content, indent=4))


def mask_geometry(mask_path):
    """(width, height, spacing_um or None) of the level-0 page of the tissue-mask TIFF (the heatmap must follow this grid)."""
    with tifffile.TiffFile(mask_path) as tf:
        pg = tf.pages[0]
        h, w = pg.shape[:2]
        sp = None
        try:
            xr = pg.tags["XResolution"].value
            unit = pg.tags["ResolutionUnit"].value
            ppu = xr[0] / xr[1]
            unit = getattr(unit, "name", str(unit)).upper()
            if "CENTIMETER" in unit or unit in ("3", "RESUNIT.CENTIMETER"):
                sp = 1e4 / ppu
            elif "INCH" in unit or unit in ("2", "RESUNIT.INCH"):
                sp = 25400.0 / ppu
        except Exception:
            pass
    return int(w), int(h), sp


def tile_heat(coords, attn, wsi_dims0, out_wh, tile_px0=1024):
    """Per-tile attention -> uint8 map of size out_wh=(W,H) (the mask grid). Tile attention is min-max scaled over the slide to 1..255
    (0 = no tile / background). Each tile paints a (tile_px0 * W/W0)-px square."""
    W, H = out_wh
    sx, sy = W / wsi_dims0[0], H / wsi_dims0[1]
    a = np.asarray(attn, np.float64)
    lo, hi = a.min(), a.max()
    v = np.ones_like(a) if hi <= lo else (a - lo) / (hi - lo)
    v8 = (1 + np.round(v * 254)).astype(np.uint8)
    heat = np.zeros((H, W), np.uint8)
    tw, th = max(1, int(round(tile_px0 * sx))), max(1, int(round(tile_px0 * sy)))
    order = np.argsort(v8)  # paint low first so overlaps keep the larger value
    for i in order:
        x0, y0 = int(round(coords[i][0] * sx)), int(round(coords[i][1] * sy))
        heat[y0:y0 + th, x0:x0 + tw] = np.maximum(heat[y0:y0 + th, x0:x0 + tw], v8[i])
    return heat


def zero_outside_mask(heat, mask_path, low_res_mask=None, rows=2048):
    """heat (H, W) on the mask level-0 grid: set 0 wherever the provided mask is 0 (in place). Reads the mask level 0 in strips
    (OpenSlide, tifffile fallback); if neither matches the heatmap size, nearest-upsamples low_res_mask (tissue fraction > 0)."""
    H, W = heat.shape
    if mask_path is None:
        mask_path = ""
    try:
        import openslide
        from owlsub.tiling import _tiff_dtype
        dt = _tiff_dtype(mask_path)
        if dt is not None and dt != np.uint8:
            raise ValueError("non-uint8 mask: OpenSlide would truncate it")
        ms = openslide.OpenSlide(mask_path)
        if tuple(ms.level_dimensions[0]) != (W, H):
            raise ValueError("size mismatch")
        for y in range(0, H, rows):
            hh = min(rows, H - y)
            a = np.asarray(ms.read_region((0, y), 0, (W, hh)))
            heat[y:y + hh][~((a[..., :3].max(-1) > 0) & (a[..., 3] > 0))] = 0
        return "openslide"
    except Exception:
        pass
    for reader in ("tifffile", "pil"):
        try:
            if reader == "tifffile":
                a = tifffile.imread(mask_path, key=0)
            else:
                from PIL import Image
                Image.MAX_IMAGE_PIXELS = None
                a = np.asarray(Image.open(mask_path))
            if a.shape[:2] != (H, W):
                raise ValueError("size mismatch")
            heat[(a.max(-1) if a.ndim == 3 else a) == 0] = 0
            return reader
        except Exception:
            pass
    if low_res_mask is not None:
        mh, mw = low_res_mask.shape
        xi = np.minimum((np.arange(W) * mw) // W, mw - 1)
        for y in range(0, H, rows):
            yi = np.minimum((np.arange(y, min(H, y + rows)) * mh) // H, mh - 1)
            heat[y:y + len(yi)][low_res_mask[yi][:, xi] <= 0] = 0
        return "upsampled"
    return "none"


def write_heatmap_tiff(path, heat, spacing_um=None, tile=512):
    """8-bit, tiled, multiresolution (top-level-IFD pyramid, 2x steps down to <= tile px) TIFF with resolution tags (cm) when spacing is known."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    kw = dict(dtype=np.uint8, tile=(tile, tile), compression="deflate", photometric="minisblack")
    if spacing_um:
        res = (1e4 / spacing_um, 1e4 / spacing_um)
        kw.update(resolution=res, resolutionunit="CENTIMETER")
    levels = [heat]
    while max(levels[-1].shape) > tile * 2:
        im = levels[-1]
        h2, w2 = (im.shape[0] // 2) * 2, (im.shape[1] // 2) * 2
        levels.append(im[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2).max(axis=(1, 3)))  # max-pool keeps hot tiles visible
    with tifffile.TiffWriter(path, bigtiff=True) as tw:
        tw.write(levels[0], **kw)   # pyramid as consecutive top-level IFDs (same layout as the provided tissue masks; OpenSlide/ASAP readable)
        for k, lv in enumerate(levels[1:], 1):
            kk = dict(kw)
            if spacing_um:
                kk["resolution"] = (res[0] / 2 ** k, res[1] / 2 ** k)
            tw.write(lv, subfiletype=1, **kk)
    return len(levels)


def thumbnail(wsi_path, max_side=1600):
    import openslide
    s = openslide.OpenSlide(wsi_path)
    W, H = s.dimensions
    lvl = s.get_best_level_for_downsample(max(W, H) / max_side)
    im = s.read_region((0, 0), lvl, s.level_dimensions[lvl]).convert("RGB")
    im.thumbnail((max_side, max_side))
    return im, (W, H)
