"""Results by threat (Table 4) with the two-level bootstrap over GRPO seeds and instances (27B planners against the
completed heuristic, the four standard splits pooled)."""
from .common import *
H, D = {}, {}
for sp in SPLITS:
    for i, q in base(sp, "geometric_complete").items():
        H[i] = q; D[i] = json.load(open(f"{DATA}/{i}.json"))["drone"]
rng = np.random.default_rng(1); out = {}
for n in ("27B names", "27B props"):
    R = [dict() for _ in range(3)]
    for sp in SPLITS:
        for s in range(3): R[s].update({i: r["qr"] for i, r in llm(PL[n], f"grpo_s{s}", sp).items()})
    for d in sorted(set(D.values())):
        ids = [i for i in sorted(H) if D[i] == d]
        A = np.array([[R[s][i] for s in range(3)] for i in ids]); h = np.array([H[i] for i in ids]); bs = []
        for _ in range(5000):
            si = rng.integers(0, 3, 3); j = rng.integers(0, len(ids), len(ids)); bs.append((A[j][:, si].mean(1) - h[j]).mean())
        lo, hi = np.percentile(bs, [2.5, 97.5]); m = float((A.mean(1) - h).mean())
        out[f"{n} {d}"] = [m, float(lo), float(hi)]
        print(f"{n:9s} {d:6s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
json.dump(out, open(f"{NEW}/threat_two_level.json", "w"), indent=1)
