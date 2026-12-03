"""What do the trained policies copy and what do they infer? Overlap with the reference and site attributes."""
from .common import *
from cuas_gym.cli import load
from cuas_gym.prompt import anon_map
REF = {}
def ref_action(iid):
    if iid not in REF:
        inst, v = load(DATA, iid); REF[iid] = (inst, set(map(tuple, v.action_of(v.reference()["rows"]))))
    return REF[iid]
def answer_set(r, anon, inst):
    inv = {v: k for k, v in anon_map(inst).items()} if anon else {}
    return {(int(s), inv.get(t, t)) for s, t in r["action"]}
def jacc(a, b): return len(a & b) / max(1, len(a | b))
out = {}
for name, tag in PL.items():
    anon = "anon" in tag
    for stage, runs in (("sft", ["sft"]), ("grpo", ["grpo_s0", "grpo_s1", "grpo_s2"])):
        J, EX, SITEJ, TYPEOK = {}, {}, {}, {}
        for sp in SPLITS:
            j, ex, sj, tok = [], [], [], []
            for st in runs:
                for r in llm(tag, st, sp).values():
                    if not r["valid"]: continue
                    inst, R = ref_action(r["iid"]); A = answer_set(r, anon, inst)
                    j.append(jacc(A, R)); ex.append(A == R)
                    sj.append(jacc({s for s, _ in A}, {s for s, _ in R}))
                    tok.append({t for _, t in A} == {t for _, t in R})
            J[sp], EX[sp], SITEJ[sp], TYPEOK[sp] = np.mean(j), np.mean(ex), np.mean(sj), np.mean(tok)
        out[f"{name} {stage}"] = {"jaccard": J, "exact": EX, "site_jaccard": SITEJ, "same_type_set": TYPEOK}
        print(f"{name:10s} {stage:4s} J=" + " ".join(f"{J[s]:.2f}" for s in SPLITS) + "  exact=" + " ".join(f"{EX[s]:.2f}" for s in SPLITS)
              + "  types=" + " ".join(f"{TYPEOK[s]:.2f}" for s in SPLITS))
# site attributes of line-of-sight placements: chosen vs not chosen (trained GRPO planners and reference)
def site_stats(choices):
    dh, dr = [], []
    for inst, chosen_sites in choices:
        hz = {s["id"]: float(np.mean(s["horizon"])) for s in inst.sites}; rel = {s["id"]: s["rel"] for s in inst.sites}
        c = [s for s in chosen_sites]; n = [s for s in hz if s not in chosen_sites]
        if c and n:
            dh.append(np.mean([hz[s] for s in c]) - np.mean([hz[s] for s in n])); dr.append(np.mean([rel[s] for s in c]) - np.mean([rel[s] for s in n]))
    return float(np.mean(dh)), float(np.mean(dr)), len(dh)
print("\nLOS placements: mean horizon (deg) and height above median (m), chosen minus not chosen")
for label, tag, anon in [("reference", None, False)] + [(n, t, "anon" in t) for n, t in PL.items()]:
    ch = []
    for sp in SPLITS:
        if tag is None:
            for i in base(sp, "geometric_complete"):
                inst, R = ref_action(i); ch.append((inst, {s for s, t in R if inst.needlos[t]}))
        else:
            for st in ("grpo_s0", "grpo_s1", "grpo_s2"):
                for r in llm(tag, st, sp).values():
                    if not r["valid"]: continue
                    inst, _ = ref_action(r["iid"]); A = answer_set(r, anon, inst)
                    ch.append((inst, {s for s, t in A if inst.needlos.get(t, True)}))
    dh, dr, n = site_stats(ch); out[f"sites {label}"] = {"d_horizon": dh, "d_rel": dr, "n": n}
    print(f"{label:10s} d_horizon={dh:+.2f}  d_rel={dr:+.1f}  (n={n})")
json.dump(out, open(f"{NEW}/imitation.json", "w"), indent=1)
