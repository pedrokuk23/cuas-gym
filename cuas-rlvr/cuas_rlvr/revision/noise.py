"""Noisy stated ranges (Table 7C). `make` builds data/gym2_noise10 and data/gym2_noise25 (physics unchanged);
the default action compares the seed-0 answers on them with the answers on the exact ranges."""
import glob, shutil, sys, zlib
from .common import *
def make():
    for lvl in (10, 25):
        out = f"data/gym2_noise{lvl}"; os.makedirs(out, exist_ok=True); true = {}
        for sp in ("test_id", "test_sensor"):
            for f in sorted(glob.glob(f"{DATA}/{sp}-*.json")):
                if f.endswith(".ref.json"): continue
                m = json.load(open(f)); iid = m["iid"]
                rng = np.random.default_rng(zlib.crc32(iid.encode()) + lvl)
                true[iid] = dict(m["drange"])
                m["drange"] = {t: (round(float(d) * float(rng.uniform(1 - lvl / 100, 1 + lvl / 100)), 1) if d > 0 else d) for t, d in m["drange"].items()}
                json.dump(m, open(f"{out}/{iid}.json", "w"))
                for ext in (".npz", ".ref.json"): shutil.copy(f"{DATA}/{iid}{ext}", f"{out}/{iid}{ext}")
        json.dump(true, open(f"{out}/drange_true.json", "w")); print(out)
def compare():
    out = {}
    for n, tag in PL.items():
        for L in (10, 25):
            a, b = [], []
            for sp in ("test_id", "test_sensor"):
                d = llm(tag, f"grpo_s0_noise{L}", sp, NEW); o = llm(tag, "grpo_s0", sp)
                for i in sorted(d): a.append(d[i]["qr"]); b.append(o[i]["qr"])
            pdf = paired(a, b); out[f"{n} {L}"] = {"noisy": float(np.mean(a)), "exact": float(np.mean(b)), "diff": pdf}
            print(f"{n:10s} +-{L}%: exact {np.mean(b):.3f} noisy {np.mean(a):.3f}  diff {pdf[0]:+.3f} [{pdf[1]:+.3f}, {pdf[2]:+.3f}]")
    json.dump(out, open(f"{NEW}/noise.json", "w"), indent=1)
make() if sys.argv[1:] == ["make"] else compare()
