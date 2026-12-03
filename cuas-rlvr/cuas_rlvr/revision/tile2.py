"""Distant tile (region C, Copernicus N39 W106): every planner, paired differences with the completed heuristic (Table 12)."""
from .common import *
sp = "test_tile2"
g = base(sp, "geometric_complete", NEW); ids = sorted(g)
rnd = {}
for r in csv.DictReader(open(f"{NEW}/baselines_{sp}.csv")):
    if r["method"] == "random": rnd.setdefault(r["iid"], []).append(float(r["qr"]))
rows = [("Random feasible", {i: float(np.mean(v)) for i, v in rnd.items()}), ("Geometric heuristic", base(sp, "geometric", NEW)),
        ("Completed heuristic", g), ("Greedy (matrix)", base(sp, "greedy", NEW)),
        ("Surrogate + greedy", surrogate(sp, "properties", res=NEW, suffix="_test_tile2"))]
for n, tag in PL.items():
    runs = [d for s in range(10) if (d := llm(tag, f"grpo_s{s}", sp, NEW))]
    rows.append((f"{n} ({len(runs)} seeds)", {i: float(np.mean([d[i]["qr"] for d in runs])) for i in ids}))
# control of the property-based 27B configuration retrained with truncated answers kept in the loss (gpu/fix27.sh)
fix = [d for s in range(3) if (d := llm("q38_27banon", f"grpofix_s{s}", sp, NEW))]
if fix: rows.append((f"27B props, truncation control ({len(fix)} seeds)", {i: float(np.mean([d[i]["qr"] for d in fix])) for i in ids}))
out = {}
for lab, d in rows:
    q = np.array([d[i] for i in ids]); lo, hi = ci(q); pdf = paired(q, [g[i] for i in ids])
    out[lab] = {"mean": float(q.mean()), "ci": [lo, hi], "vs_heur": pdf}
    print(f"{lab:28s} {q.mean():.3f} [{lo:.3f}, {hi:.3f}]  vs heuristic {pdf[0]:+.3f} [{pdf[1]:+.3f}, {pdf[2]:+.3f}]")
json.dump(out, open(f"{NEW}/tile2.json", "w"), indent=1)
