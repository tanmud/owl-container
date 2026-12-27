"""CONCH v1.5 tile encoder (the patch encoder released with TITAN) + optional TITAN slide encoder, loaded OFFLINE from a local
snapshot of the gated HF repo MahmoodLab/TITAN (CC-BY-NC-ND 4.0; keep the image private). Same call as extract_conch15.py:
  titan = AutoModel.from_pretrained(<TITAN dir>, trust_remote_code=True); conch, transform = titan.return_conch()
Tiles: 1024x1024 level-0 read, bicubic resize to 512x512, CONCH eval transform, fp16 autocast on GPU.
OWL_STUB_MODEL=1 gives the weight-free random-projection stand-in used only for CPU wiring tests."""
import os
import numpy as np
import torch
import openslide  # import before transformers (libjpeg ABI order, see extract_phikon.py)
from PIL import Image

READ_SIZE, TILE_SIZE, FEAT_DIM = 1024, 512, 768
STUB = os.environ.get("OWL_STUB_MODEL") == "1"


def load_titan(titan_dir, device):
    """-> (titan, conch, transform). TITAN kept on cpu until needed."""
    if STUB:
        import torchvision.transforms as T
        g = torch.Generator().manual_seed(0)
        W = torch.randn(3, FEAT_DIM, generator=g)

        class Stub(torch.nn.Module):
            def forward(self, x):
                return x.mean((2, 3)) @ W
        return None, Stub().eval().to(device), T.Compose([T.Resize(224), T.ToTensor()])
    # Vision tower only: load conch_v1_5.py straight from the local snapshot (bypasses TITAN's text tower/tokenizer,
    # which needs sentencepiece and fails under transformers 5.x) and the local conch weights (no hub access).
    import importlib.util, json
    from types import SimpleNamespace
    import torchvision.transforms as T
    spec = importlib.util.spec_from_file_location("conch_v1_5_local", os.path.join(titan_dir, "conch_v1_5.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cc = SimpleNamespace(**json.load(open(os.path.join(titan_dir, "config.json")))["conch_config"])
    enc = mod.VisionTransformer(patch_size=cc.patch_size, embed_dim=cc.context_dim, depth=cc.depth, num_heads=cc.num_heads,
                                mlp_ratio=cc.mlp_ratio, qkv_bias=cc.qkv_bias, init_values=cc.init_values)
    pool = mod.AttentionalPooler(d_model=cc.embed_dim, context_dim=cc.context_dim, n_queries=cc.pooler_n_queries_contrast)
    conch = mod.EncoderWithAttentionalPooler(encoder=enc, attn_pooler_contrast=pool, embed_dim=cc.embed_dim)
    conch.load_state_dict(torch.load(os.path.join(titan_dir, "conch_v1_5_pytorch_model.bin"), map_location="cpu"), strict=True)
    transform = T.Compose([T.Resize(448, interpolation=T.InterpolationMode.BILINEAR), T.CenterCrop(448), T.ToTensor(),
                           T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    return None, conch.to(device).eval(), transform


class Tiles(torch.utils.data.Dataset):
    def __init__(self, wsi_path, coords, transform):
        self.p, self.c, self.t, self.s = wsi_path, coords, transform, None

    def __len__(self):
        return len(self.c)

    def __getitem__(self, i):
        if self.s is None:
            self.s = openslide.OpenSlide(self.p)  # one handle per worker
        im = self.s.read_region((int(self.c[i][0]), int(self.c[i][1])), 0, (READ_SIZE, READ_SIZE)).convert("RGB")
        return self.t(im.resize((TILE_SIZE, TILE_SIZE), Image.BICUBIC))


def coord_order(coords, seed=0):
    """Pseudo-random tile order keyed on each tile's own level-0 (x, y) (splitmix64 hash): a uniform random order whose relative
    order of surviving tiles does not change when other tiles are removed, so a max_tiles/time cut gives NESTED subsets
    (removing mask regions only drops tiles from the encoded subset and pulls in the next ones; no resampling noise)."""
    c = np.asarray(coords, np.int64).reshape(-1, 2)
    with np.errstate(over="ignore"):
        z = (c[:, 0].astype(np.uint64) << np.uint64(32)) ^ c[:, 1].astype(np.uint64) ^ np.uint64(seed * 0x9E3779B97F4A7C15 % 2**64)
        z = z + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return np.lexsort((np.arange(len(c)), z))


@torch.no_grad()
def encode_tiles(conch, transform, wsi_path, coords, device, batch_size=64, num_workers=4, log=print, max_tiles=0, deadline=None, seed=0):
    """Encode tiles in a fixed pseudo-random order (coord_order; so that a time/size budget always leaves a uniform random subset). Returns (feats (n,768) float32,
    idx (n,) indices into coords of the encoded tiles). Stops after max_tiles tiles or when time.monotonic() > deadline (checked per batch)."""
    import time
    perm = coord_order(coords, seed)
    if max_tiles and max_tiles < len(perm):
        perm = perm[:max_tiles]
    dl = torch.utils.data.DataLoader(Tiles(wsi_path, coords[perm], transform), batch_size=batch_size,
                                     num_workers=num_workers, shuffle=False)
    out, n = [], 0
    for x in dl:
        x = x.to(device, non_blocking=True)
        if device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                y = conch(x)
        else:
            y = conch(x)
        assert y.shape[1] == FEAT_DIM, f"expected {FEAT_DIM}-d, got {tuple(y.shape)}"
        out.append(y.float().cpu().numpy())
        n += len(x)
        if (len(out) % 20) == 0:
            log(f"  encoded {n}/{len(perm)} tiles")
        if deadline is not None and time.monotonic() > deadline and n < len(perm):
            log(f"  encode time budget reached after {n}/{len(coords)} tiles; using this uniform random subset")
            break
    return np.concatenate(out), perm[:n]


@torch.no_grad()
def titan_slide_embedding(titan, feats, coords, device, patch_size_lv0=READ_SIZE):
    """Same call as extract_titan_slide.py (bf16 autocast on GPU)."""
    titan = titan.to(device).eval()
    f, c = torch.from_numpy(feats).to(device), torch.from_numpy(coords).to(device)
    if device.type == "cuda":
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e = titan.encode_slide_from_patch_features(f, c, patch_size_lv0)
    else:
        e = titan.encode_slide_from_patch_features(f, c, patch_size_lv0)
    titan.to("cpu")
    return e.float().cpu().reshape(-1).numpy()
