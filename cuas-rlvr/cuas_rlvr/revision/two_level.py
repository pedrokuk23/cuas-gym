"""Two-level bootstrap (training seeds x instances) for the main paired comparisons."""
from .common import *
B = 5000
def mat(tag, sp):
    ids, runs = seed_runs(tag, sp)
    return ids, np.array([[r[i] for r in runs] for i in ids])   # (n, n_seeds)
def hboot(QA, QB=None, ref=None, seed=0):
    """QA: (n, sA) seed matrix; QB: (n, sB) seed matrix or None; ref: (n,) fixed comparator."""
    rng = np.random.default_rng(seed); n = QA.shape[0]; out = []
    for _ in range(B):
        ii = rng.integers(0, n, n)
        a = QA[ii][:, rng.integers(0, QA.shape[1], QA.shape[1])].mean(1)
        b = QB[ii][:, rng.integers(0, QB.shape[1], QB.shape[1])].mean(1) if QB is not None else ref[ii]
        out.append((a - b).mean())
    d = QA.mean(1) - (QB.mean(1) if QB is not None else ref)
    return float(d.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))
res = {}
for sp in SPLITS:
    g = base(sp, "geometric_complete")
    for size in ("7B", "8B", "27B"):
        idsN, QN = mat(PL[f"{size} names"], sp); idsP, QP = mat(PL[f"{size} props"], sp)
        assert idsN == idsP
        ref = np.array([g[i] for i in idsN])
        sftN = llm(PL[f"{size} names"], "sft", sp); sftP = llm(PL[f"{size} props"], "sft", sp)
        res[(sp, size, "names-heur")] = (hboot(QN, ref=ref), paired(QN.mean(1), ref))
        res[(sp, size, "props-heur")] = (hboot(QP, ref=ref), paired(QP.mean(1), ref))
        res[(sp, size, "props-names")] = (hboot(QP, QN), paired(QP.mean(1), QN.mean(1)))
        res[(sp, size, "grpo-sft names")] = (hboot(QN, ref=np.array([sftN[i]["qr"] for i in idsN])), paired(QN.mean(1), [sftN[i]["qr"] for i in idsN]))
        res[(sp, size, "grpo-sft props")] = (hboot(QP, ref=np.array([sftP[i]["qr"] for i in idsP])), paired(QP.mean(1), [sftP[i]["qr"] for i in idsP]))
    i7, Q7 = mat(PL["7B names"], sp); i27, Q27 = mat(PL["27B names"], sp)
    res[(sp, "27B-7B", "names")] = (hboot(Q27, Q7), paired(Q27.mean(1), Q7.mean(1)))
flip = []
for k, (h, p) in res.items():
    sig_h = h[1] > 0 or h[2] < 0; sig_p = p[1] > 0 or p[2] < 0
    if sig_h != sig_p: flip.append(k)
    print(k, "two-level", [round(x, 3) for x in h], "instance-only", [round(x, 3) for x in p], "" if sig_h == sig_p else "<-- CHANGES")
print("comparisons:", len(res), "significance changes:", len(flip))
json.dump({" | ".join(k): {"two_level": h, "instance_only": p} for k, (h, p) in res.items()}, open(f"{NEW}/two_level_bootstrap.json", "w"), indent=1)
