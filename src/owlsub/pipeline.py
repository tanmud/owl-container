"""End-to-end single-slide inference for the R3 'CONCH composition' model (GC entrypoint inference.py and the local CLI both use predict())."""
import os, time, json, glob, resource
import numpy as np
import torch

from . import tiling, encoder, calibration, outputs, composition, report

HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.abspath(os.path.join(HERE, "..", ".."))


def _first(patterns):
    for p in patterns:
        m = sorted(glob.glob(p))
        if m:
            return m[0]
    return None


def find_inputs(input_dir):
    def pick(sub):
        d = os.path.join(input_dir, "images", sub)
        return _first([f"{d}/*.tif", f"{d}/*.tiff", f"{d}/*.svs", f"{d}/*.mha", f"{d}/*"])
    return pick("prostatectomy-wsi"), pick("prostatectomy-tissue-mask")


class Bundle:
    """Loaded once at server start: config, calibration, CONCH v1.5 vision tower, composition model."""

    def __init__(self, config_path=None, weights_dir=None, device=None):
        self.cfg = json.load(open(config_path or os.path.join(SUB, "config", "config.json")))
        self.weights = weights_dir or os.environ.get("OWL_WEIGHTS_DIR") or self._default_weights()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.cal = calibration.load(os.path.join(self.weights, "calibration.json"))
        self.manifest = json.load(open(os.path.join(self.weights, "manifest.json")))
        t0 = time.time()
        _, self.conch, self.transform = encoder.load_titan(os.path.join(self.weights, self.cfg["conch_dir"]), self.device)
        self.model = composition.Composition(os.path.join(self.weights, "model.npz"))
        self.load_s = time.time() - t0
        self.names = None   # optional static tissue-type names of the 32 prototypes (explanation only; never feeds the risk)
        try:
            pn = json.load(open(os.path.join(self.weights, "proto_names.json")))
            if len(pn["labels"]) == self.model.C: self.names = pn["labels"]
        except Exception:
            pass

    @staticmethod
    def _default_weights():
        for d in ("/opt/ml/model", "/opt/owl/weights"):
            if os.path.exists(os.path.join(d, "manifest.json")):
                return d
        raise FileNotFoundError("no weights dir with manifest.json (/opt/ml/model or /opt/owl/weights); set OWL_WEIGHTS_DIR")


def removal_curve(model, x, q, order, n_full, fracs, rng):
    """Exact risk after removing the top-fraction tiles by `order` (descending) vs the same number of random tiles. Uses EM sufficient statistics."""
    ws, num = model.stats(x, q)
    out = []
    for f in fracs:
        k = int(round(f * len(x)))
        res = {}
        for name, sel in (("top", order[:k]), ("bottom", order[::-1][:k]), ("random", rng.choice(len(x), k, replace=False))):
            if k == 0:
                sel = np.zeros(0, int)
            ws_r = ws - q[sel].sum(0, dtype=np.float64)
            num_r = num - q[sel].T.astype(np.float64) @ np.asarray(x[sel], np.float64)
            res[name] = float(model.risk_from_stats(ws_r, num_r, n_full, len(x) - k))
        out.append(res)
    return out


def fill_unencoded(coords, idx, a):
    """Attribution for every tile: encoded tiles keep theirs, the rest copy the nearest encoded tile (only used if a time/size budget cut encoding)."""
    if len(idx) == len(coords):
        full = np.empty(len(coords)); full[idx] = a; return full
    from scipy.spatial import cKDTree
    full = np.full(len(coords), np.nan); full[idx] = a
    miss = np.where(np.isnan(full))[0]
    _, nn = cKDTree(coords[idx].astype(float)).query(coords[miss].astype(float))
    full[miss] = a[nn]
    return full


def _peak_gpu():
    return torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0


def _heat_geometry(mask_path, wsi_dims0, log=print):
    """Heatmap grid = the tissue mask's level-0 grid (TIFF via tifffile tags, .mha via its header); else WSI/16."""
    try:
        if mask_path and mask_path.lower().endswith(".mha"):
            a, sp = tiling.read_mha(mask_path)
            return int(a.shape[1]), int(a.shape[0]), sp
        if mask_path:
            return outputs.mask_geometry(mask_path)
    except Exception as e:
        log(f"WARNING: mask geometry unreadable ({e}); heatmap on the WSI/16 grid")
    return wsi_dims0[0] // 16, wsi_dims0[1] // 16, None


def _minimal_report(rp, case, risk, yrs, cat, n_tiles):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.dirname(rp), exist_ok=True)
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.08, 0.92, f"Case {case}", fontsize=16, weight="bold")
    fig.text(0.08, 0.86, f"Estimated overall survival: {yrs:.2f} years; risk category: {cat} (model risk {risk:.3f}).", fontsize=11)
    fig.text(0.08, 0.83, f"Based on {n_tiles} tissue tiles inside the provided tissue mask.", fontsize=11)
    fig.savefig(rp, format="pdf")
    plt.close(fig)


def _empty_mask_outputs(bundle, wsi_path, mask_path, out_dir, case, info, T, t_start, log):
    """The provided mask contains no tissue tile: no image evidence. Output the training-median risk, an all-zero heatmap
    on the mask grid and a one-page report saying so (outputs stay valid)."""
    cfg = bundle.cfg
    sock = cfg["sockets"]
    risk = float(np.median(bundle.cal["train_risk_sorted"]))
    cat = calibration.category(risk, bundle.cal)
    yrs = calibration.years(risk, bundle.cal)
    log(f"no tiles on the provided tissue mask -> training-median risk {risk:.5f}, years {yrs:.2f}, category {cat}")
    outputs.write_json(os.path.join(out_dir, sock["years"]), yrs)
    outputs.write_json(os.path.join(out_dir, sock["category"]), cat)
    _, wsi_dims0 = outputs.thumbnail(wsi_path)
    W, H, sp = _heat_geometry(mask_path, wsi_dims0, log)
    if sp is None and info.get("mpp") == info.get("mpp") and info.get("mpp") is not None:
        sp = info["mpp"] * wsi_dims0[0] / W
    heat = np.zeros((H, W), np.uint8)
    n_lv = outputs.write_heatmap_tiff(os.path.join(out_dir, sock["heatmap_dir"], "output.tif"), heat, sp)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rp = os.path.join(out_dir, sock["report"])
    os.makedirs(os.path.dirname(rp), exist_ok=True)
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.08, 0.92, f"Case {case}", fontsize=16, weight="bold")
    fig.text(0.08, 0.86, "The provided tissue mask contains no tissue region large enough to analyze.", fontsize=11)
    fig.text(0.08, 0.83, f"No image evidence: the cohort-median estimate is reported (risk category: {cat}).", fontsize=11)
    fig.savefig(rp, format="pdf")
    plt.close(fig)
    T["total"] = time.monotonic() - t_start
    return dict(case=case, n_tiles=0, n_encoded=0, risk=risk, years=yrs, category=cat, times_s=T, heatmap_wh=[W, H],
                heatmap_levels=n_lv, heatmap_spacing_um=sp, mpp=info.get("mpp"), empty_mask=True)


def predict(bundle, wsi_path, mask_path, out_dir, case=None, log=print, keep_features=None):
    cfg, dev, M = bundle.cfg, bundle.device, bundle.model
    T = {}
    t_start = time.monotonic()
    case = case or os.path.splitext(os.path.basename(wsi_path))[0]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t = time.time()
    coords, info = tiling.tile_coords_safe(wsi_path, mask_path, cfg["tile"]["read_size"], cfg["tile"]["read_size"], 0,
                                           timeout_s=float(os.environ.get("OWL_TILING_TIMEOUT_S", "240")), log=log,
                                           clam_min_frac=float(cfg["tile"].get("mask_min_frac", 0.5)))
    T["tiling"] = time.time() - t
    log(f"tiling ({info.get('method')}): {len(coords)} tiles, seg_level {info['seg_level']}, mpp {info['mpp']:.4f}, {T['tiling']:.1f}s")
    if abs(info["mpp"] - 0.2425) > 0.02:
        log(f"WARNING: level-0 mpp {info['mpp']} != ~0.2425 (40x); 1024-px reads will not be 20x")
    N = len(coords)
    if N == 0:
        return _empty_mask_outputs(bundle, wsi_path, mask_path, out_dir, case, info, T, t_start, log)

    t = time.time()
    env_max = int(os.environ.get("OWL_MAX_TILES", "0")) or cfg["encode"]["max_tiles"]
    env_budget = float(os.environ.get("OWL_ENCODE_BUDGET_S", "0")) or cfg["encode"]["budget_s"]
    feats, idx = encoder.encode_tiles(bundle.conch, bundle.transform, wsi_path, coords, dev, batch_size=cfg["encode"]["batch_size"],
                                      num_workers=min(cfg["encode"]["num_workers"], max(1, len(os.sched_getaffinity(0)) - 1)), log=log,
                                      max_tiles=env_max, deadline=t_start + T["tiling"] + env_budget)
    T["encode"] = time.time() - t
    n_enc = len(idx)
    log(f"encode: {feats.shape} of {N} tiles, {T['encode']:.1f}s, finite={bool(np.isfinite(feats).all())}")
    assert np.isfinite(feats).all() and n_enc > 0
    if keep_features:
        np.savez_compressed(keep_features, features=feats, coords=coords[idx], idx=idx, all_coords=coords)

    t = time.time()
    q = M.responsibilities(feats)
    risk, a, a_pi, a_mu = M.attribution(feats, n_full=N)
    T["model"] = time.time() - t
    assert np.isfinite(risk), "non-finite risk"
    cat = calibration.category(risk, bundle.cal)
    yrs = calibration.years(risk, bundle.cal)
    log(f"risk {risk:.5f}  years {yrs:.2f}  category {cat}  (model {T['model']:.1f}s)")

    # faithfulness curve (exact, via EM sufficient statistics)
    fr = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20]
    order = np.argsort(-a)
    curve = removal_curve(M, feats, q, order, N, fr, np.random.default_rng(0))

    a_full = fill_unencoded(coords, idx, a)
    sock = cfg["sockets"]
    outputs.write_json(os.path.join(out_dir, sock["years"]), yrs)
    outputs.write_json(os.path.join(out_dir, sock["category"]), cat)
    thumb, wsi_dims0 = outputs.thumbnail(wsi_path)
    W, H, sp = _heat_geometry(mask_path, wsi_dims0, log)
    if sp is None and info["mpp"] == info["mpp"]:
        sp = info["mpp"] * wsi_dims0[0] / W
    heat = outputs.tile_heat(coords, a_full, wsi_dims0, (W, H), cfg["tile"]["read_size"])
    if mask_path:
        zm = outputs.zero_outside_mask(heat, mask_path)
        if zm == "none":
            try:
                zm = outputs.zero_outside_mask(heat, None, low_res_mask=tiling._read_mask(wsi_path, mask_path)[0])
            except Exception as e:
                log(f"WARNING: could not apply the mask to the heatmap: {e}")
        log(f"heatmap zeroed outside the tissue mask ({zm}); nonzero px {int((heat > 0).sum())}")
    n_lv = outputs.write_heatmap_tiff(os.path.join(out_dir, sock["heatmap_dir"], "output.tif"), heat, sp)
    T["total_before_report"] = time.monotonic() - t_start
    proto_of = q.argmax(1)
    try:
        report.write_report(os.path.join(out_dir, sock["report"]), case=case, risk=risk, years=yrs, category=cat, cal=bundle.cal, model=M,
                            heat=heat, thumb=thumb, coords_enc=coords[idx], a=a, a_pi=a_pi, a_mu=a_mu, proto_of=proto_of, pi=None,
                            curve=curve, fracs=fr, names=bundle.names, wsi_path=wsi_path, n_tiles=N, n_enc=n_enc, timings=T)
    except Exception as e:  # the prediction is already written: never lose the case to a plotting error
        import traceback
        traceback.print_exc()
        log(f"WARNING: full report failed ({e!r}); writing a one-page report")
        _minimal_report(os.path.join(out_dir, sock["report"]), case, risk, yrs, cat, N)
    T["total"] = time.monotonic() - t_start
    stats = dict(case=case, n_tiles=int(N), n_encoded=int(n_enc), risk=risk, years=yrs, category=cat, times_s=T, peak_gpu_gib=_peak_gpu(),
                 peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, heatmap_wh=[W, H], heatmap_levels=n_lv,
                 heatmap_spacing_um=sp, mpp=info["mpp"], attr_min=float(a.min()), attr_max=float(a.max()), attr_sum_pi=float(a_pi.sum()),
                 attr_sum_mu=float(a_mu.sum()), removal_curve=dict(fracs=fr, rows=curve))
    return stats
