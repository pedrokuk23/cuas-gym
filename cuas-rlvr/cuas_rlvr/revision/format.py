"""Observation-format test (Appendix C-K): the trained Qwen2.5-7B planners (seeds 0-2) on the in-distribution and
unseen-sensor splits with the reworded observation of cuas_rlvr.format_eval (answers in results/rev/*_reworded_*.jsonl,
scripts/format_mac.sh), paired with their answers to the original observation."""
from .common import *
out = {}
for n, tag in (("7B names", "v2_q7b"), ("7B props", "v2anon_q7b")):
    for sp in ("test_id", "test_sensor"):
        rw = [llm(tag, f"grpo_s{s}_reworded", sp, NEW) for s in (0, 1, 2)]; og = [llm(tag, f"grpo_s{s}", sp) for s in (0, 1, 2)]
        ids = sorted(rw[0])
        a = np.mean([[r[i]["qr"] for i in ids] for r in rw], 0); b = np.mean([[o[i]["qr"] for i in ids] for o in og], 0)
        va = float(np.mean([[r[i]["valid"] for i in ids] for r in rw])); vb = float(np.mean([[o[i]["valid"] for i in ids] for o in og]))
        pdf = paired(a, b)
        out[f"{n} {sp}"] = {"orig": float(b.mean()), "reworded": float(a.mean()), "diff": pdf, "valid_orig": vb, "valid_reworded": va}
        print(f"{n:9s} {sp:12s} original {b.mean():.3f} reworded {a.mean():.3f}  diff {pdf[0]:+.3f} [{pdf[1]:+.3f}, {pdf[2]:+.3f}]  valid {vb:.2f} -> {va:.2f}")
json.dump(out, open(f"{NEW}/format.json", "w"), indent=1)
