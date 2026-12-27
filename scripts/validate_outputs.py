"""Check one case's /output against the GC interface. usage: validate_outputs.py <out_dir> <tissue_mask.tif> -> prints JSON summary, exit 1 on failure."""
import json, os, re, sys, glob
import numpy as np, tifffile, openslide
out, mask = sys.argv[1], sys.argv[2]
res, errs = {}, []
def need(c, m):
    if not c: errs.append(m)
y = json.load(open(f"{out}/overall-survival-years.json")); need(isinstance(y, float) and np.isfinite(y), f"years not finite float: {y!r}"); res["years"] = y
c = json.load(open(f"{out}/prostate-cancer-risk-classification.json")); need(c in ("low", "medium", "high"), f"bad category {c!r}"); res["category"] = c
pdf = open(f"{out}/pathology-report.pdf", "rb").read(); n = len(re.findall(rb"/Type\s*/Page[^s]", pdf)); need(pdf[:4] == b"%PDF" and 1 <= n <= 5, f"pdf pages {n}"); res["pdf_pages"] = n
tifs = glob.glob(f"{out}/images/prostatectomy-overall-survival-attribution-heatmap/*.tif"); need(len(tifs) == 1, f"heatmap files {tifs}")
if tifs:
    with tifffile.TiffFile(tifs[0]) as tf, tifffile.TiffFile(mask) as tm:
        p, pm = tf.pages[0], tm.pages[0]
        need(p.dtype == np.uint8, f"dtype {p.dtype}"); need(p.is_tiled, "not tiled"); need(p.shape == pm.shape[:2], f"shape {p.shape} vs mask {pm.shape}")
        sub = p.pages if hasattr(p, "pages") else None
        nsub = len(tf.pages) - 1; need(nsub >= 1, "no reduced-resolution pages")
        res.update(heatmap_shape=list(p.shape), heatmap_subifds=int(nsub), heatmap_res_tags=[str(p.tags[k].value) for k in ("XResolution", "ResolutionUnit") if k in p.tags], mask_res_tags=[str(pm.tags[k].value) for k in ("XResolution", "ResolutionUnit") if k in pm.tags])
        a = p.asarray(); res.update(heat_nonzero_frac=float((a > 0).mean()), heat_max=int(a.max()))
    s = openslide.OpenSlide(tifs[0]); res["openslide_levels"] = s.level_count; res["openslide_dims"] = list(s.dimensions); need(s.level_count >= 2, "openslide sees 1 level")
print(json.dumps(dict(ok=not errs, errors=errs, **res), default=str)); sys.exit(1 if errs else 0)
