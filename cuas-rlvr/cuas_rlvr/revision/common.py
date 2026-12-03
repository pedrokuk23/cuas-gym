import csv, json, os
import numpy as np
RES = "results/v2"          # outputs of the original experiments
NEW = "results/rev"         # outputs of the revision (distant tile, noisy ranges, extra 8B seeds, probes)
DATA = "data/gym2"
TILE2 = "data/gym2_tile2"
SPLITS = ["test_id", "test_terrain", "test_sensor", "test_scale"]
PL = {"7B names": "v2_q7b", "7B props": "v2anon_q7b", "8B names": "q3_8b", "8B props": "q3_8banon",
      "27B names": "q38_27b", "27B props": "q38_27banon"}

def jl(f): return {json.loads(l)["iid"]: json.loads(l) for l in open(f)} if os.path.exists(f) else None

def llm(tag, st, sp, res=RES):
    return jl(os.path.join(res, f"mlx_{tag}_{st}_{sp}.jsonl"))

def base(sp, method, res=RES):
    return {r["iid"]: float(r["qr"]) for r in csv.DictReader(open(os.path.join(res, f"baselines_{sp}.csv"))) if r["method"] == method}

def surrogate(sp, mode="properties", seeds=(0, 1, 2), res=RES, suffix=""):
    out = {}
    for s in seeds:
        for r in csv.DictReader(open(f"{res}/surrogate/surrogate_{mode}_s{s}{suffix}.csv")):
            if r["split"] == sp: out.setdefault(r["iid"], []).append(float(r["qr"]))
    return {k: float(np.mean(v)) for k, v in out.items()}

def seed_runs(tag, sp, res=RES, new=NEW):
    """QR dicts of every GRPO seed available: the released seeds 0-2 and any extra seed in results/rev."""
    runs = []
    for s in range(10):
        d = llm(tag, f"grpo_s{s}", sp, res) or llm(tag, f"grpo_s{s}", sp, new)
        if d: runs.append({i: r["qr"] for i, r in d.items()})
    ids = sorted(set.intersection(*[set(r) for r in runs]))
    return ids, runs

def paired(a, b, B=5000, seed=0):
    d = np.asarray(a) - np.asarray(b); rng = np.random.default_rng(seed)
    m = [rng.choice(d, len(d)).mean() for _ in range(B)]
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def ci(x, B=2000, seed=0):
    rng = np.random.default_rng(seed); m = [np.mean(rng.choice(x, len(x))) for _ in range(B)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
