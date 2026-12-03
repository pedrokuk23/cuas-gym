"""Faithfulness of the rationales of the trained planners (valid answers, all GRPO seeds, standard splits)."""
import re
from .common import *
from cuas_gym.prompt import anon_map
from cuas_gym.instances import load_instance
TYPES = ["radar", "eo", "rid", "rf", "ac"]
SITE = re.compile(r"[Ss]ite (\d+)(?: \((-?[\d.]+), (-?[\d.]+)\) km)?")
HZ = re.compile(r"mean horizon (?:is )?(?:about |of |around )?(-?[\d.]+) ?deg")
COST = re.compile(r"(?:(?:[Cc]ost|[Bb]udget) so far:?(?: is)?|[Cc]umulative cost:?) (\d+(?:\.\d+)?)")
SPLIT = re.compile(r"\n|(?<=[.;])\s+(?=(?:(?:radar|eo|rid|rf|ac|[a-h]) at )?[Ss]ite \d+\b)")
HDR = re.compile(r"\b([a-h]|radar|eo|rid|rf|ac) (-?[\d.]+) km for cost (\d+(?:\.\d+)?)")
INST = {}
def inst(iid):
    if iid not in INST: INST[iid] = load_instance(DATA, iid)
    return INST[iid]

def analyse(r, anon):
    I = inst(r["iid"]); m = {s["id"]: s for s in I.sites}
    lab = anon_map(I) if anon else {t: t for t in I.types}
    inv = {v: k for k, v in lab.items()}
    text = r["text"].split("<answer>")[0].replace("\u2212", "-")
    act = {(int(s), inv.get(t, t)) for s, t in r["action"]}
    ann, coord, hz, costs, rej, over = [], [], [], [], [], []
    for unit in SPLIT.split(text):
        mt = SITE.search(unit)
        if not mt: continue
        sid = int(mt.group(1))
        if mt.group(2) is not None: coord.append(sid in m and abs(float(mt.group(2)) - m[sid]["x"]) <= 0.051 and abs(float(mt.group(3)) - m[sid]["y"]) <= 0.051)
        c = COST.search(unit)
        low = unit.lower()
        if ("so far" not in low and "cumulative cost" not in low) or "skip" in low:
            continue
        if re.search(r"exceed|over budget|over the budget|no budget left|not enough budget|too expensive|cannot afford", low) and (c is None or float(c.group(1)) > I.budget):
            rej.append(sid); continue
        rest = unit[:mt.start()] + " " + unit[mt.end():]
        if anon:
            tm = re.search(r"(?:^[\s\-*]*|[:,]|\ban?)\s*([a-h])\b(?:,| sensor| at|;)", rest)
            t = inv.get(tm.group(1)) if tm else None
        else:
            tm = re.search(r"\b(radar|eo|rid|rf|ac)\b", rest)
            t = tm.group(1) if tm else None
        ann.append((sid, t)); costs.append(float(c.group(1)) if c else None)
        over.append(c is not None and float(c.group(1)) > I.budget + 1e-9)
        h = HZ.search(unit)
        if h and sid in m:
            hz.append(abs(float(h.group(1)) - float(np.mean(m[sid]["horizon"]))))
    A = set(ann)
    extra_items = [(a, o) for a, o in zip(ann, over) if a not in act]
    extra_over = sum(1 for a, o in extra_items if o); extra_in = len(extra_items) - extra_over
    # running-cost arithmetic of the announced list
    cum = np.cumsum([I.cost.get(t, np.nan) if t else np.nan for _, t in ann]) if ann else []
    arith = [abs(a - b) < 1e-6 for a, b in zip(costs, cum) if a is not None]
    hdr = []
    for mt in HDR.finditer(text):
        t = inv.get(mt.group(1), mt.group(1)) if anon else mt.group(1)
        if t in I.cost:
            hdr.append(abs(float(mt.group(2)) - I.drange[t]) < 0.051 and abs(float(mt.group(3)) - I.cost[t]) < 1e-6)
    return {"n_ann": len(A), "exact": A == act, "extra": len(A - act), "missing": len(act - A),
            "coord": coord, "hz": hz, "arith": arith, "hdr": hdr, "has_ann": len(A) > 0, "rejected": len(rej), "extra_over": extra_over, "extra_in": extra_in}

def summarize(rows):
    R = [x for x in rows if x is not None]
    allc = sum([x["coord"] for x in R], []); allh = np.array(sum([x["hz"] for x in R], []))
    alla = sum([x["arith"] for x in R], []); allhd = sum([x["hdr"] for x in R], [])
    return {"answers": len(R), "with_list": float(np.mean([x["has_ann"] for x in R])),
            "exact_match": float(np.mean([x["exact"] for x in R])),
            "ans_with_extra": float(np.mean([x["extra"] > 0 for x in R])),
            "ans_with_missing": float(np.mean([x["missing"] > 0 for x in R])),
            "only_overbudget": float(np.mean([(not x["exact"]) and x["extra_in"] == 0 and x["missing"] == 0 and x["extra_over"] > 0 for x in R])),
            "other_mismatch": float(np.mean([(not x["exact"]) and not (x["extra_in"] == 0 and x["missing"] == 0 and x["extra_over"] > 0) for x in R])),
            "ans_extra_overbudget_step": float(np.mean([x["extra_over"] > 0 for x in R])),
            "ans_extra_within_budget": float(np.mean([x["extra_in"] > 0 for x in R])),
            "ans_with_flagged_rejection": float(np.mean([x["rejected"] > 0 for x in R])),
            "coord_ok": float(np.mean(allc)) if allc else None,
            "hz_n": int(len(allh)), "hz_mae": float(allh.mean()) if len(allh) else None,
            "hz_within_0.1": float((allh <= 0.051 + 0.05).mean()) if len(allh) else None,
            "hz_within_1": float((allh <= 1.0).mean()) if len(allh) else None,
            "arith_ok": float(np.mean(alla)) if alla else None,
            "hdr_ok": float(np.mean(allhd)) if allhd else None}

if __name__ == "__main__":
    out = {}
    for name, tag in PL.items():
        anon = "anon" in tag
        for stage in ["sft", "grpo"]:
            rows = []
            runs = [f"grpo_s{s}" for s in (0, 1, 2)] if stage == "grpo" else ["sft"]
            for st in runs:
                for sp in SPLITS:
                    d = llm(tag, st, sp)
                    if d is None: continue
                    rows += [analyse(r, anon) for r in d.values() if r["valid"]]
            out[f"{name} {stage}"] = summarize(rows)
            s = out[f"{name} {stage}"]
            print(f"{name:10s} {stage:4s} n={s['answers']:4d} list={s['with_list']:.2f} exact={s['exact_match']:.3f} extra={s['ans_with_extra']:.3f} "
                  f"missing={s['ans_with_missing']:.3f} rej={s['ans_with_flagged_rejection']:.3f} xo={s['ans_extra_overbudget_step']:.3f} xi={s['ans_extra_within_budget']:.3f} coord={s['coord_ok']:.3f} hzMAE={s['hz_mae']:.2f} hz<=0.1={s['hz_within_0.1']:.2f} hz<=1={s['hz_within_1']:.2f} "
                  f"arith={s['arith_ok']:.3f} hdr={s['hdr_ok']}")
    os.makedirs(NEW, exist_ok=True); json.dump(out, open(f"{NEW}/rationale_check.json", "w"), indent=1)
