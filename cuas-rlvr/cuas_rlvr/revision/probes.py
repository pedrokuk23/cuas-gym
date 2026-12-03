"""Exploration and range-swap probes (Table 7) for the three 7B seeds."""
from cuas_gym.instances import load_instance
from cuas_gym.prompt import anon_map
from .common import *
def explore(path, anon):
    n = k = 0
    for r in jl(path).values():
        if not r["valid"]: continue
        n += 1; lab = anon_map(load_instance(DATA, r["iid"])).get("ac") if anon else "ac"
        k += any(t == lab for _, t in r["action"])
    return k, n
def explore_all(path, anon):   # probe files hold 8 samples per instance: count every line
    n = k = 0
    for l in open(path):
        r = json.loads(l)
        if not r["valid"]: continue
        n += 1; lab = anon_map(load_instance(DATA, r["iid"])).get("ac") if anon else "ac"
        k += any(t == lab for _, t in r["action"])
    return k, n
def swap(path):
    R = [json.loads(l) for l in open(path)]; out = {}
    for key in ("orig", "swap"):
        na = sum(r[key]["n_a"] for r in R); nb = sum(r[key]["n_b"] for r in R)
        out[key] = {"cam_frac": na / max(1, na + nb), "qr": float(np.mean([r[key]["qr"] for r in R]))}
    return out
res = {}
for tag, anon in (("v2_q7b", False), ("v2anon_q7b", True)):
    for s in (0, 1, 2):
        for kind in ("explore", "swap"):
            f = next((p for p in (f"{RES}/probe_{kind}_{tag}_grpo_s{s}.jsonl", f"{NEW}/probe_{kind}_{tag}_grpo_s{s}.jsonl") if os.path.exists(p)), None)
            if f: res[f"{kind} {tag} s{s}"] = explore_all(f, anon) if kind == "explore" else swap(f); print(kind, tag, s, res[f"{kind} {tag} s{s}"])
json.dump(res, open(f"{NEW}/probes_all_seeds.json", "w"), indent=1)
