import argparse
import csv
import math
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np



def folder_name(label):
    return re.sub(r'[<>:"/\\|?*]+', "_", str(label)).strip(" .") or "_unnamed"


def spread(groups, n, rng):
    """Split n over groups {key: count} as evenly as possible (water-filling) -> {key: n taken}."""
    take = {k: 0 for k in groups}
    left = dict(groups)
    while n > 0 and left:
        share = max(n // len(left), 1)
        for k in sorted(left, key=lambda k: left[k]):
            if n <= 0:
                break
            t = min(share, left[k], n)
            take[k] += t
            left[k] -= t
            n -= t
        left = {k: v for k, v in left.items() if v > 0}
    return take



SRC = Path("images_by_name")            # input: one folder of images per validated name
OUT = Path("images_by_class")           # output: one folder per sub-class
CAP = 1500
MAX_K = 9                 # auto: the largest k tried
MAX_K_FIXED = 4           # fixed rule: crops / CAP rounded up, at most this
SIL_MIN = 0.10            # auto: below this best silhouette there is no real structure -> fixed rule
SIL_SAMPLE = 2000
MIN_CLUSTER = 150
PCA_DIMS = 50
BATCH = 64
SEED = 42
IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


# ------------------------------------------------------------------ features ---

_MODEL = None


def model():
    global _MODEL
    if _MODEL is None:
        if not os.environ.get("KERAS_BACKEND"):
            import importlib.util
            os.environ["KERAS_BACKEND"] = next(b for b in ("tensorflow", "torch", "jax")
                                               if importlib.util.find_spec(b))
        import keras
        print(f"ResNet50 (ImageNet) with Keras {keras.__version__} / {os.environ['KERAS_BACKEND']}"
              " (the weights are downloaded once, ~100 MB)", flush=True)
        _MODEL = keras.applications.ResNet50(include_top=False, weights="imagenet", pooling="avg",
                                             input_shape=(224, 224, 3))
    return _MODEL


def load(path):
    """Crop -> 224 x 224 RGB, padded to a square with the crop's own border colour (no stretching)."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    a = np.asarray(im)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]).mean(axis=0).astype(np.uint8)
    side = max(im.size)
    sq = Image.new("RGB", (side, side), tuple(int(v) for v in border))
    sq.paste(im, ((side - im.size[0]) // 2, (side - im.size[1]) // 2))
    return np.asarray(sq.resize((224, 224), Image.BILINEAR), dtype=np.float32)


def features(files, cache):
    """-> array (n, 2048); cached per name."""
    names = [f.name for f in files]
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if list(z["files"]) == names:
            return z["feats"]
    m = model()                                        # first: it chooses the Keras backend (torch here)
    from keras.applications.resnet50 import preprocess_input
    out = []
    for i in range(0, len(files), BATCH):
        x = preprocess_input(np.stack([load(f) for f in files[i:i + BATCH]]))
        out.append(np.asarray(m.predict(x, verbose=0)))
        if (i // BATCH) % 20 == 0:
            print(f"    features {min(i + BATCH, len(files)):,}/{len(files):,}", flush=True)
    feats = np.concatenate(out).astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, files=np.array(names), feats=feats)
    return feats


# ------------------------------------------------------------------ SOM ---

def reduce(feats, dims=PCA_DIMS):
    x = (feats - feats.mean(0)) / (feats.std(0) + 1e-6)
    u, s, vt = np.linalg.svd(x - x.mean(0), full_matrices=False)
    return x @ vt[:min(dims, vt.shape[0])].T


def som(x, rows, cols, epochs=40, seed=SEED):
    """Batch SOM on a rows x cols grid -> (node of every sample, node weights)."""
    rng = np.random.default_rng(seed)
    k = rows * cols
    grid = np.array([(r, c) for r in range(rows) for c in range(cols)], dtype=float)
    w = x[rng.choice(len(x), k, replace=False)].copy()
    gd = ((grid[:, None, :] - grid[None, :, :]) ** 2).sum(-1)
    sig0, sig1 = max(rows, cols) / 2.0, 0.3
    for e in range(epochs):
        sig = sig0 * (sig1 / sig0) ** (e / max(epochs - 1, 1))
        bmu = ((x[:, None, :] - w[None]) ** 2).sum(-1).argmin(1)
        h = np.exp(-gd / (2 * sig * sig))                    # node x node neighbourhood
        hb = h[:, bmu]                                       # node x sample
        w = (hb @ x) / (hb.sum(1, keepdims=True) + 1e-12)
    bmu = ((x[:, None, :] - w[None]) ** 2).sum(-1).argmin(1)
    return bmu, w


def grid(k):
    """The most square rows x cols grid with k nodes."""
    r = max(d for d in range(1, int(math.isqrt(k)) + 1) if k % d == 0)
    return r, k // r


def cluster_k(x, k, min_size):
    bmu, w = som(x, *grid(k))
    return merge_small(bmu, w, min_size)


def silhouette(x, labels):
    from sklearn.metrics import silhouette_score
    if len(set(labels.tolist())) < 2:
        return None
    return float(silhouette_score(x, labels, sample_size=min(SIL_SAMPLE, len(x)), random_state=SEED))


def choose(feats, n, a):
    """-> (node per crop, rule, scores text)."""
    x = reduce(feats)
    scores = {}
    if a.k == "auto":
        best = None
        for k in range(2, min(a.max_k, n // a.min_cluster) + 1):
            node = cluster_k(x, k, a.min_cluster)
            sil = silhouette(x, node)
            m = len(set(node.tolist()))
            scores[k] = (sil, m)
            if sil is not None and (best is None or sil > best[0]):
                best = (sil, node)
        txt = " ".join(f"{k}:{'-' if s is None else f'{s:.3f}'}" + (f"({m})" if m != k else "")
                       for k, (s, m) in scores.items())
        if best and best[0] >= a.sil_min:
            return best[1], "auto", txt
    else:
        txt = ""
    k = min(MAX_K_FIXED, max(1, math.ceil(n / a.cap)))
    node = np.zeros(n, dtype=int) if k == 1 else cluster_k(x, k, a.min_cluster)
    return node, "fixed", txt


def merge_small(bmu, w, min_size):
    """Nodes with fewer than min_size crops go to the nearest node that is large enough."""
    sizes = Counter(bmu.tolist())
    big = [n for n, s in sizes.items() if s >= min_size]
    if not big:
        return np.zeros_like(bmu)
    out = bmu.copy()
    for n, s in sizes.items():
        if s < min_size:
            out[bmu == n] = min(big, key=lambda b: ((w[n] - w[b]) ** 2).sum())
    return out


# ------------------------------------------------------------------ the cap ---

def cap_cluster(items, cap, rng):
    """items: [dict with season, station] -> the kept ones (evenly over season, then station)."""
    if len(items) <= cap:
        return items
    by = defaultdict(lambda: defaultdict(list))
    for it in items:
        by[it["season"]][it["station"]].append(it)
    kept = []
    for s, n_s in spread({s: sum(len(v) for v in st.values()) for s, st in by.items()}, cap, rng).items():
        for st, n in spread({st: len(v) for st, v in by[s].items()}, n_s, rng).items():
            kept += rng.sample(by[s][st], n)
    return kept


def montage(paths, target, n=48, cell=96):
    from PIL import Image
    if not paths:
        return
    pick = random.Random(SEED).sample(paths, min(n, len(paths)))
    cols = 8
    rows = math.ceil(len(pick) / cols)
    sheet = Image.new("RGB", (cols * cell, rows * cell), "white")
    for i, p in enumerate(pick):
        im = Image.open(p).convert("RGB")
        im.thumbnail((cell - 4, cell - 4))
        sheet.paste(im, ((i % cols) * cell + 2, (i // cols) * cell + 2))
    target.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(target, quality=85)


# ------------------------------------------------------------------ main ---

def read_manifest(src):
    meta = {}
    p = src / "harvest_manifest.csv"
    if p.exists():
        with open(p, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                meta[(r["folder"], r["file"])] = r
    else:
        print("no harvest_manifest.csv: the cap is then random, without the season / station spread")
    return meta


def write_csv(path, rows, bom=False):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig" if bom else "utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\r\n")
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default=str(SRC))
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--cap", type=int, default=CAP)
    p.add_argument("--k", choices=["auto", "fixed"], default="auto")
    p.add_argument("--max-k", type=int, default=MAX_K)
    p.add_argument("--sil-min", type=float, default=SIL_MIN)
    p.add_argument("--min-cluster", type=int, default=MIN_CLUSTER)
    p.add_argument("--labels", default="")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--redo", action="store_true")
    a = p.parse_args()
    src, out = Path(a.src), Path(a.out)
    meta = read_manifest(src)
    folders = sorted(d for d in src.iterdir() if d.is_dir() and not d.name.startswith("_"))
    if a.labels:
        want = {folder_name(x.strip()) for x in a.labels.split(",") if x.strip()}
        folders = [d for d in folders if d.name in want]
    out.mkdir(parents=True, exist_ok=True)
    label_of = {f: r["label"] for (f, _), r in meta.items()}
    assign_path, summ_path, trans_path = (out / "cluster_assignments.csv", out / "cluster_summary.csv",
                                          out / "class_name_translation_flowcamN.csv")
    old = {}                                           # earlier runs: keep their rows for names not redone now
    for path, key in ((assign_path, "folder"), (summ_path, "folder"), (trans_path, "translated_label")):
        if path.exists():
            with open(path, encoding="utf-8-sig") as fh:
                old[path] = list(csv.DictReader(fh))
    assign, summary, trans = [], [], []
    done_names = set()

    for i, d in enumerate(folders, 1):
        files = sorted(f for f in d.iterdir() if f.suffix.lower() in IMG_EXT)
        n = len(files)
        if not n:
            continue
        rng = random.Random(f"{SEED}:{d.name}")
        label = label_of.get(d.name, d.name)
        marker = out / "_done" / f"{d.name}.txt"
        if marker.exists() and not a.redo and not a.dry:
            print(f"[{i}/{len(folders)}] {d.name:<45} done before (--redo to do it again)")
            continue
        if n < 2 * a.min_cluster:
            node, rule, scores = np.zeros(n, dtype=int), "too few", ""
        elif a.k == "fixed" and n <= a.cap:
            node, rule, scores = np.zeros(n, dtype=int), "fixed", ""
        else:
            node, rule, scores = choose(features(files, src / "_features" / f"{d.name}.npz"), n, a)
        # number the clusters 1..m by size (largest first)
        order = [nd for nd, _ in Counter(node.tolist()).most_common()]
        cid = {nd: j + 1 for j, nd in enumerate(order)}
        m = len(order)
        groups = defaultdict(list)
        for f, nd in zip(files, node.tolist()):
            r = meta.get((d.name, f.name), {})
            groups[cid[nd]].append({"path": f, "season": r.get("season", "unknown"),
                                    "station": r.get("station", "unknown"), "mongo_id": r.get("mongo_id", ""),
                                    "node": nd})
        if not a.dry:                                  # classes of an earlier run of this name go first
            import re
            pat = re.compile(re.escape(d.name) + r"(_SOM(fix)?\d+)?$")
            for old_dir in [out / d.name] + list(out.glob(f"{d.name}_SOM*")):
                if old_dir.is_dir() and pat.fullmatch(old_dir.name):
                    shutil.rmtree(old_dir)
        sizes, kept_sizes = [], []
        for c in range(1, m + 1):
            cls = (d.name if rule == "too few" else
                   f"{d.name}_SOMfix{c}" if rule == "fixed" else f"{d.name}_SOM{c}")
            kept = cap_cluster(groups[c], a.cap, rng)
            kept_ids = {id(x) for x in kept}
            sizes.append(len(groups[c]))
            kept_sizes.append(len(kept))
            for it in groups[c]:
                assign.append({"folder": d.name, "label": label, "class": cls, "file": it["path"].name,
                               "som_node": it["node"], "status": "kept" if id(it) in kept_ids else "over_cap",
                               "season": it["season"], "station": it["station"], "mongo_id": it["mongo_id"]})
            trans.append({"original_label": cls, "translated_label": label})
            if not a.dry:
                tdir = out / cls
                tdir.mkdir(parents=True, exist_ok=True)
                for it in kept:
                    shutil.copy2(it["path"], tdir / it["path"].name)
                montage([it["path"] for it in kept], out / "_montages" / f"{cls}.jpg")
        summary.append({"folder": d.name, "label": label, "crops": n, "rule": rule, "clusters": m,
                        "silhouette_per_k": scores,
                        "sizes": " ".join(map(str, sizes)), "kept": " ".join(map(str, kept_sizes)),
                        "kept_total": sum(kept_sizes)})
        done_names.add(d.name)
        print(f"[{i}/{len(folders)}] {d.name:<45} {n:>5,} crops -> {m} class(es), {rule:<7}: "
              + "  ".join(f"{s:,}" + (f"->{kp:,}" if kp != s else "") for s, kp in zip(sizes, kept_sizes))
              + (f"   [silhouette {scores}]" if scores else ""), flush=True)
        if not a.dry:
            marker.parent.mkdir(exist_ok=True)
            marker.write_text(f"{m} classes\n")

    if a.dry:
        print("\n(dry run: nothing copied, no tables written)")
        return
    keep_old = lambda path, key: [r for r in old.get(path, []) if r.get(key) not in done_names]
    write_csv(assign_path, keep_old(assign_path, "folder") + assign)
    write_csv(summ_path, keep_old(summ_path, "folder") + summary)
    done_labels = {r["label"] for r in summary}
    write_csv(trans_path, [r for r in old.get(trans_path, []) if r["translated_label"] not in done_labels] + trans,
              bom=True)
    total = sum(r["kept_total"] for r in summary)
    print(f"\n{len(summary)} names done, {total:,} crops in {out}")


if __name__ == "__main__":
    main()
