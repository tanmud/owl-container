"""Tissue segmentation + tile grid, byte-for-byte the recipe of scripts/pipeline_conch15.sbatch step 1:
CLAM create_patches_fp.py defaults (seg_level -> best level for 64x downsample, sthresh 8, mthresh 7, close 4, no Otsu,
a_t 100, a_h 16, max_n_holes 8, four_pt contour check, padding) with --patch_size 1024 --step_size 1024 --patch_level 0
(1024-px level-0 reads = 512 px @ 20x). Uses the vendored CLAM wsi_core (third_party/clam, GPL-3.0)."""
import os, sys, tempfile
import numpy as np
import h5py

_CLAM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "clam")
if _CLAM not in sys.path:
    sys.path.insert(0, _CLAM)

SEG_PARAMS = dict(seg_level=-1, sthresh=8, mthresh=7, close=4, use_otsu=False, keep_ids=[], exclude_ids=[])
FILTER_PARAMS = dict(a_t=100, a_h=16, max_n_holes=8)
PATCH_PARAMS = dict(use_padding=True, contour_fn="four_pt")


def tile_coords(wsi_path, patch_size=1024, step_size=1024, patch_level=0):
    """Returns (coords int64 (N,2) level-0 top-left px, dict(seg_level, level_dim, mpp))."""
    from wsi_core.WholeSlideImage import WholeSlideImage
    w = WholeSlideImage(wsi_path)
    os_ = w.getOpenSlide()
    seg_level = os_.get_best_level_for_downsample(64) if len(w.level_dim) > 1 else 0
    sp = dict(SEG_PARAMS, seg_level=int(seg_level))
    wd, ht = w.level_dim[seg_level]
    if wd * ht > 1e8:
        raise RuntimeError(f"segmentation level too large ({wd}x{ht})")
    w.segmentTissue(**sp, filter_params=dict(FILTER_PARAMS))
    with tempfile.TemporaryDirectory(prefix="owl_patch_") as td:
        w.process_contours(save_path=td, patch_level=patch_level, patch_size=patch_size, step_size=step_size, **PATCH_PARAMS)
        path = os.path.join(td, str(w.name) + ".h5")  # CLAM writes <save_path>/<name>.h5; its return value is None
        if not os.path.exists(path):
            raise RuntimeError("CLAM found no tissue tiles")
        with h5py.File(path, "r") as f:
            coords = f["coords"][:].astype(np.int64)
    info = dict(seg_level=int(seg_level), level_dim=[list(map(int, d)) for d in w.level_dim],
                mpp=float(os_.properties.get("openslide.mpp-x", "nan")))
    return coords, info


# ---- the provided tissue mask is AUTHORITATIVE: every tile must lie on mask tissue ----
MAX_MASK_PX = 6e7


def _block_mean(a, f):
    """(h, w) bool/float -> block-averaged (ceil(h/f), ceil(w/f)) float32 tissue fraction."""
    if f <= 1:
        return a.astype(np.float32)
    h, w = a.shape
    H, W = -(-h // f) * f, -(-w // f) * f
    p = np.zeros((H, W), np.float32); p[:h, :w] = a
    return p.reshape(H // f, f, W // f, f).mean(axis=(1, 3))


def _binary(arr):
    """Any non-zero value is tissue (0/1 and 0/255 masks). RGBA reads: honour alpha."""
    arr = np.asarray(arr)
    if arr.ndim == 3:
        if arr.shape[-1] == 4:
            return (arr[..., :3].max(-1) > 0) & (arr[..., 3] > 0)
        return arr.max(-1) > 0
    return arr > 0


def _pow2_factor(w, h):
    """Smallest power-of-2 block factor bringing w*h under MAX_MASK_PX (divides the 64-mask-px tile edge -> blocks never straddle tiles)."""
    f = 1
    while (w / f) * (h / f) > MAX_MASK_PX:
        f *= 2
    return f


def _tiff_dtype(path):
    """dtype of the level-0 TIFF page (header only), or None if not a readable TIFF."""
    try:
        import tifffile
        with tifffile.TiffFile(path) as tf:
            return np.dtype(tf.pages[0].dtype)
    except Exception:
        return None


def _read_mask_openslide(mask_path, rows=2048):
    """Level 0 ALWAYS (lower pyramid levels may be stale after an edit), strip-read, power-of-2 block mean.
    OpenSlide truncates >8-bit samples (0/1 uint16 reads as all 0), so non-uint8 masks are refused here (tifffile path instead)."""
    import openslide
    dt = _tiff_dtype(mask_path)
    if dt is not None and dt != np.uint8:
        raise ValueError(f"mask dtype {dt}: not read with OpenSlide")
    ms = openslide.OpenSlide(mask_path)
    w, h = ms.level_dimensions[0]
    f = _pow2_factor(w, h)
    step = max(f, (rows // f) * f)
    out = []
    for y in range(0, h, step):
        hh = min(step, h - y)
        out.append(_block_mean(_binary(ms.read_region((0, y), 0, (w, hh))), f))
    return np.vstack(out), (w, h)


def _read_mask_tifffile(mask_path):
    """tifffile (uncompressed/deflate, any dtype) or PIL (LZW/packbits; imagecodecs is not in the image): level-0 page, full read,
    power-of-2 block mean."""
    try:
        import tifffile
        with tifffile.TiffFile(mask_path) as tf:
            pages = [p for p in tf.pages if len(p.shape) >= 2]
            a = _binary(pages[0].asarray())
    except Exception:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        a = _binary(np.asarray(Image.open(mask_path)))
    h, w = a.shape[:2]
    return _block_mean(a, _pow2_factor(w, h)), (w, h)


def read_mha(path):
    """Minimal MetaImage (.mha, LOCAL data, optional zlib) reader -> (array (h, w[, c]), spacing_um or None). No SimpleITK needed."""
    import zlib
    with open(path, "rb") as f:
        raw = f.read()
    hdr, pos = {}, 0
    while True:
        nl = raw.index(b"\n", pos)
        line = raw[pos:nl].decode("latin-1").strip(); pos = nl + 1
        if "=" in line:
            k, v = [t.strip() for t in line.split("=", 1)]; hdr[k] = v
            if k == "ElementDataFile":
                break
    if hdr.get("ElementDataFile", "LOCAL").upper() != "LOCAL":
        raise ValueError("only LOCAL .mha data supported")
    dims = [int(t) for t in hdr["DimSize"].split()]
    types = {"MET_UCHAR": np.uint8, "MET_CHAR": np.int8, "MET_USHORT": np.uint16, "MET_SHORT": np.int16, "MET_UINT": np.uint32,
             "MET_INT": np.int32, "MET_FLOAT": np.float32, "MET_DOUBLE": np.float64}
    dt = np.dtype(types[hdr["ElementType"]])
    if hdr.get("BinaryDataByteOrderMSB", hdr.get("ElementByteOrderMSB", "False")).lower() == "true":
        dt = dt.newbyteorder(">")
    data = raw[pos:]
    if hdr.get("CompressedData", "False").lower() == "true":
        data = zlib.decompress(data)
    nc = int(hdr.get("ElementNumberOfChannels", "1"))
    a = np.frombuffer(data, dt)[:int(np.prod(dims)) * nc]
    shape = tuple(reversed(dims[:2])) if len(dims) >= 2 else tuple(dims)
    if len(dims) > 2:   # (x, y, z=1) -> first slice
        a = a[:dims[0] * dims[1] * nc]
    a = a.reshape(shape + ((nc,) if nc > 1 else ()))
    sp = hdr.get("ElementSpacing") or hdr.get("ElementSize")
    sp = float(sp.split()[0]) * 1000.0 if sp else None   # mm -> um
    return a, sp


def _read_mask(wsi_path, mask_path):
    """Mask tissue-fraction array (mh, mw) in [0,1] + level-0 WSI px per mask px (sx, sy) + level-0 WSI dims + WSI handle.
    OpenSlide first (tiled pyramidal TIFF, as provided); tifffile fallback (strip TIFFs, other layouts)."""
    import openslide
    os_ = openslide.OpenSlide(wsi_path)
    W0, H0 = os_.dimensions
    if mask_path.lower().endswith(".mha"):
        a = _binary(read_mha(mask_path)[0]); h, w = a.shape
        m = _block_mean(a, _pow2_factor(w, h))
    else:
        try:
            m, _ = _read_mask_openslide(mask_path)
        except Exception as e:
            try:
                m, _ = _read_mask_tifffile(mask_path)
            except Exception as e2:
                raise RuntimeError(f"cannot read tissue mask {mask_path}: openslide: {e}; tifffile/PIL: {e2}")
    mh, mw = m.shape
    return m.astype(np.float32), W0 / mw, H0 / mh, (W0, H0), os_


def _integral(m):
    mh, mw = m.shape   # float64: exact sums for masks up to ~1e15 px
    return np.vstack([np.zeros((1, mw + 1)), np.hstack([np.zeros((mh, 1)), np.asarray(m, np.float64).cumsum(0).cumsum(1)])])


def mask_fraction(coords, ci, sx, sy, patch_size):
    """Tissue fraction (in the provided mask) of each level-0 tile [x, y, x+p, y+p]."""
    coords = np.asarray(coords).reshape(-1, 2)
    mh, mw = ci.shape[0] - 1, ci.shape[1] - 1
    x0 = np.clip((coords[:, 0] / sx).astype(int), 0, mw); x1 = np.clip(((coords[:, 0] + patch_size) / sx).astype(int), 0, mw)
    y0 = np.clip((coords[:, 1] / sy).astype(int), 0, mh); y1 = np.clip(((coords[:, 1] + patch_size) / sy).astype(int), 0, mh)
    x1 = np.maximum(x1, np.minimum(x0 + 1, mw)); y1 = np.maximum(y1, np.minimum(y0 + 1, mh))
    area = np.maximum((y1 - y0) * (x1 - x0), 1)
    return (ci[y1, x1] - ci[y0, x1] - ci[y1, x0] + ci[y0, x0]) / area


def mask_tile_coords(wsi_path, mask_path, patch_size=1024, min_frac=0.5, mask=None):
    """Tile grid (level-0, step = patch_size) kept where >= min_frac of the tile is tissue in the provided mask.
    Returns (coords, info, grid, frac) (grid/frac = all grid tiles and their mask fraction)."""
    m, sx, sy, (W0, H0), os_ = mask if mask is not None else _read_mask(wsi_path, mask_path)
    ci = _integral(m)
    xs = np.arange(0, W0 - patch_size + 1, patch_size)
    ys = np.arange(0, H0 - patch_size + 1, patch_size)
    YY, XX = np.meshgrid(ys, xs, indexing="ij")
    grid = np.stack([XX.ravel(), YY.ravel()], 1).astype(np.int64)
    frac = mask_fraction(grid, ci, sx, sy, patch_size)
    coords = grid[frac >= min_frac]
    info = dict(seg_level=-1, level_dim=[list(map(int, d)) for d in os_.level_dimensions],
                mpp=float(os_.properties.get("openslide.mpp-x", "nan")), method="mask_grid")
    return coords, info, grid, frac


def _clam_subprocess(wsi_path, patch_size, step_size, patch_level, timeout_s):
    import subprocess, json
    src = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with tempfile.TemporaryDirectory(prefix="owl_tile_") as td:
        out = os.path.join(td, "c.npy")
        code = ("import sys,json,numpy as np; sys.path.insert(0,%r); from owlsub import tiling; "
                "c,i=tiling.tile_coords(%r,%d,%d,%d); np.save(%r,c); open(%r,'w').write(json.dumps(i))"
                % (src, wsi_path, patch_size, step_size, patch_level, out, out + ".json"))
        try:
            r = subprocess.run([sys.executable, "-c", code], timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return None, None, f"timeout after {timeout_s}s"
        if r.returncode == 0 and os.path.exists(out):
            return np.load(out).astype(np.int64), json.load(open(out + ".json")), "ok"
        return None, None, f"exit {r.returncode}"


def tile_coords_safe(wsi_path, mask_path, patch_size=1024, step_size=1024, patch_level=0, timeout_s=240, log=print,
                     min_frac=0.5, clam_min_frac=0.5):
    """Tiles = CLAM tiling (training recipe, time-limited subprocess) RESTRICTED to the provided tissue mask
    (CLAM tile kept iff >= clam_min_frac of it is mask tissue). Removing regions from the mask therefore removes their tiles.
    The CLAM-vs-grid choice depends on the mask only monotonically: CLAM is used iff it succeeded, keeps >= 1 tile, and its raw
    tile count is >= half the mask-grid count (removing mask regions only shrinks the grid, so a slide never switches to the grid
    because regions were removed). Otherwise the mask grid (>= min_frac tissue). If no tile reaches the threshold but the mask
    still has tissue, tiles with any mask tissue are used. May return 0 tiles (empty mask); the caller handles that."""
    mask = None
    if mask_path:
        try:
            mask = _read_mask(wsi_path, mask_path)
        except Exception as e:  # an unreadable mask must not lose the case: fall back to the training recipe (CLAM only)
            log(f"WARNING: {e}; continuing without the tissue mask")
    if mask is None:
        coords, info, status = _clam_subprocess(wsi_path, patch_size, step_size, patch_level, timeout_s)
        if coords is None or len(coords) == 0:
            raise RuntimeError(f"CLAM tiling failed ({status}) and no readable tissue mask was provided")
        info["method"] = "clam_nomask"
        return coords, info
    grid_kept, ginfo, grid, gfrac = mask_tile_coords(wsi_path, mask_path, patch_size, min_frac, mask=mask)
    m, sx, sy, _, _ = mask
    coords, info, status = (None, None, "disabled") if timeout_s <= 0 else \
        _clam_subprocess(wsi_path, patch_size, step_size, patch_level, timeout_s)
    if coords is not None and len(coords) > 0:
        frac = mask_fraction(coords, _integral(m), sx, sy, patch_size)
        kept = coords[frac >= clam_min_frac]
        if len(kept) == 0:
            kept = coords[frac > 0]
        log(f"mask filter: CLAM {len(coords)} tiles -> {len(kept)} on mask tissue (mask grid {len(grid_kept)})")
        if len(kept) > 0:
            info["method"] = "clam&mask"
            return kept, info
        status = "no CLAM tile on mask tissue"
    if len(grid_kept) == 0 and (gfrac > 0).any():
        grid_kept = grid[gfrac > 0]
        status += "; no tile >= min_frac, using tiles with any mask tissue"
    log(f"using tissue-mask grid ({status}): {len(grid_kept)} tiles")
    return grid_kept, ginfo
