"""Sensitivity of the planner ranking to the modeling assumptions (no retraining): perturbed detection matrices or
fusion rule; reference recomputed (best of the nominal reference, lazy greedy and swap local search under the
perturbed model); every saved network re-scored."""
import sys, os, pickle, copy, math
from .common import *
import cuas_gym.instances as I
from cuas_gym.cli import load
from cuas_gym.verifier import Verifier
from cuas_gym import baselines as Bl
from cuas_gym.prompt import anon_map
OUT = f"{NEW}/sensitivity"
VARIANTS = ["nominal", "corr25", "corr50", "pd80", "eo_half", "eo_sector120", "mast5", "mast20", "cell150"]

def recompute(inst, mast=None, cell=None, eo_sector=None):
    J = copy.deepcopy(inst)
    sd0 = I.scenario_dict
    def sd(x):
        d = sd0(x)
        for s in d["sensors"]:
            if mast is not None: s["mast"] = mast
            if eo_sector is not None and s["type"] == "eo":
                site = next(t for t in x.sites if t["id"] == int(s["name"].split("-")[0][1:]))
                s["sector"] = eo_sector; s["az"] = (math.degrees(math.atan2(-site["x"], -site["y"])) + 360) % 360
        if cell is not None: d["settings"]["cell"] = cell
        return d
    I.scenario_dict = sd
    try:
        I.compute_matrix(J)
    finally:
        I.scenario_dict = sd0
    return J

class CorrVerifier(Verifier):
    """Common-mode mixture: with probability rho the detections are comonotone (fused = max), else independent."""
    def __init__(self, inst, rho):
        super().__init__(inst); self.rho = rho
    def F(self, rows):
        self.evals += 1
        if not rows: return 0.0
        ind = 1.0 - self.miss(rows); mx = self.P[list(rows)].max(0)
        return float(self.w @ ((1 - self.rho) * ind + self.rho * mx))

def greedy_generic(v):
    rows, cost = [], 0.0; cur = v.F(rows); n = v.P.shape[0]
    while True:
        best, bi = 0.0, None
        for r in range(n):
            if r in rows or cost + v.cost[r] > v.budget + 1e-9: continue
            g = (v.F(rows + [r]) - cur) / v.cost[r]
            if g > best: best, bi = g, r
        if bi is None: return rows
        rows.append(bi); cost += v.cost[bi]; cur = v.F(rows)

def local_generic(v, rows, rounds=20):
    rows = list(rows); cur = v.F(rows); n = v.P.shape[0]
    for _ in range(rounds):
        improved = False
        for i in range(len(rows)):
            for r in range(n):
                if r in rows: continue
                cand = rows[:i] + rows[i + 1:] + [r]
                if v.cost[cand].sum() > v.budget + 1e-9: continue
                f = v.F(cand)
                if f > cur + 1e-12: rows, cur, improved = cand, f, True; break
            if improved: break
        if not improved:
            # try adding any affordable config
            for r in range(n):
                if r not in rows and v.cost[rows + [r]].sum() <= v.budget + 1e-9 and v.F(rows + [r]) > cur + 1e-12:
                    rows.append(r); cur = v.F(rows); improved = True; break
        if not improved: break
    return rows

def build(iid, var):
    inst, v0 = load(DATA, iid)
    nominal_ref = list(v0.reference()["rows"])
    if var == "nominal": return inst, v0, None
    J = inst
    if var == "mast5": J = recompute(inst, mast=5.0)
    elif var == "mast20": J = recompute(inst, mast=20.0)
    elif var == "cell150": J = recompute(inst, cell=150.0)
    elif var == "eo_sector120": J = recompute(inst, eo_sector=120.0)
    elif var in ("pd80", "eo_half"):
        J = copy.deepcopy(inst); P = np.asarray(J.P, np.float64).copy()
        if var == "pd80": P *= 0.8
        else:
            for k, (s, t) in enumerate(J.configs):
                if t == "eo": P[k] *= 0.5
        J.P = P
    v = CorrVerifier(J, 0.25 if var == "corr25" else 0.5) if var.startswith("corr") else Verifier(J)
    if var.startswith("corr"):
        g = greedy_generic(v); cands = [nominal_ref, g, local_generic(v, g), local_generic(v, nominal_ref)]
    else:
        g = Bl.greedy(v); cands = [nominal_ref, g, Bl.local_search(v, g), Bl.local_search(v, nominal_ref)]
    best = max(cands, key=lambda r: v.F(list(r)))
    return J, v, (list(best), v.F(list(best)))

def score(v, Fref, inst, action, anon=False):
    if anon:
        inv = {lab: t for t, lab in anon_map(inst).items()}; action = [[s, inv.get(t, t)] for s, t in action]
    rows, err = v.rows_of(action)
    return 0.0 if err else v.F(rows) / Fref

def networks(sp):
    """All saved networks per planner: dict planner -> {iid: [actions of seeds]}"""
    N = {}
    for name, tag in PL.items():
        anon = "anon" in tag
        for st in ("grpo_s0", "grpo_s1", "grpo_s2"):
            for r in llm(tag, st, sp).values():
                N.setdefault(name, {}).setdefault(r["iid"], []).append((r["action"] if r["valid"] else None, anon))
    for mode in ("properties",):
        for s in (0, 1, 2):
            for r in csv.DictReader(open(f"{RES}/surrogate/surrogate_{mode}_s{s}.csv")):
                if r["split"] == sp: N.setdefault("Surrogate + greedy", {}).setdefault(r["iid"], []).append((json.loads(r["action"]), False))
    return N

def run(var, splits=SPLITS):
    out = {}
    for sp in splits:
        N = networks(sp)
        for iid in sorted(base(sp, "geometric_complete")):
            inst, v, ref = build(iid, var)
            Fref = v.reference()["F"] if ref is None else ref[1]
            row = {}
            hc = Bl.geometric_complete(v)   # observation-only: same network as nominal
            row["Completed heuristic"] = v.F(list(hc)) / Fref
            for name, d in N.items():
                vals = [score(v, Fref, inst, a, an) if a is not None else 0.0 for a, an in d.get(iid, [])]
                row[name] = float(np.mean(vals)) if vals else None
            out[iid] = row
    os.makedirs(OUT, exist_ok=True); json.dump(out, open(f"{OUT}/{var}.json", "w"))
    return out

def table():
    from scipy.stats import kendalltau
    order = ["Completed heuristic", "Surrogate + greedy", "7B names", "7B props", "8B names", "8B props", "27B names", "27B props"]
    means = lambda o: [float(np.mean([r[k] for r in o.values() if r[k] is not None])) for k in order]
    nom = json.load(open(f"{OUT}/nominal.json")); mn = means(nom); out = {}
    for v in VARIANTS:
        o = json.load(open(f"{OUT}/{v}.json")); m = means(o); ids = sorted(o)
        d = {k: paired([o[i][k] for i in ids], [o[i]["Completed heuristic"] for i in ids]) for k in ("27B names", "27B props")}
        out[v] = {"means": dict(zip(order, m)), "tau": float(kendalltau(mn, m).statistic), "27B-heur": d}
        print(f"{v:13s} " + " ".join(f"{x:.3f}" for x in m) + f"  tau={out[v]['tau']:.2f}")
    json.dump(out, open(f"{OUT}/summary.json", "w"), indent=1)

if __name__ == "__main__":
    arg = sys.argv[1]
    if arg == "table": table()
    else:
        for var in (VARIANTS if arg == "all" else [arg]): run(var)
        table() if arg == "all" else None
