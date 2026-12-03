"""Observation-format test: the trained planners answer the same instances with the observation written in a
different layout and wording (same information, same answer format). Runs eval_mlx with the reworded prompt.

    python3 -m cuas_rlvr.format_eval --model mlx-community/Qwen2.5-7B-Instruct-4bit --adapter ckpt/v2_q7b_grpo_s0 \
        --data data/gym2 --split test_id --out results/rev/mlx_v2_q7b_grpo_s0_reworded_test_id.jsonl
"""
import cuas_gym.prompt as P

QUARTER = {"NE": "north-east", "NW": "north-west", "SW": "south-west", "SE": "south-east"}
DIRNAME = {"N": "N", "NE": "NE", "E": "E", "SE": "SE", "S": "S", "SW": "SW", "W": "W", "NW": "NW"}


def reworded_prompt(inst, attrs=True):
    """Same content as cuas_gym.prompt.build_prompt (version-2 instances), in another order, layout, and wording."""
    anon = P.anon_on()
    lab = P.anon_map(inst) if anon else None
    L = ["OBJECTIVE",
         "Pick sensor types and installation sites so that a small drone flying over the area of interest is detected "
         "with the highest weighted probability. Fusion rule: a cell counts as missed only when all installed sensors miss it.",
         "",
         f"AVAILABLE BUDGET: {inst.budget:g} units",
         ""]
    if anon:
        L.append("SENSORS THAT CAN BE INSTALLED (each type is named by a letter and characterized only by its properties; "
                 "several types may share a site, and every type can go on every site)")
    else:
        L.append("SENSORS THAT CAN BE INSTALLED (several types may share a site, and every type can go on every site)")
    for t in (sorted(inst.types, key=lambda t: lab[t]) if anon else inst.types):
        los = "line of sight required" if inst.needlos[t] else "works without line of sight"
        name = lab[t] if anon else f"{t} ({inst.variant[t]['label']})"
        L.append(f"* {name}: price {inst.cost[t]:g}; reaches {inst.drange[t]:g} km against this drone at this height "
                 f"over flat open ground; {los}")
    q = dict(zip(["NE", "NW", "SW", "SE"], inst.quad_w))
    L += ["",
          "THREAT",
          f"{P.drone_text(inst.drone)}. Height above ground: {inst.alt:g} m.",
          "",
          "AREA OF INTEREST",
          "Corner points as (east; north), in kilometres from the area centre: " +
          " ".join(f"({x:.1f}; {y:.1f})" for x, y in P._roi_km(inst)),
          "Relative importance of each quarter: " + ", ".join(f"{QUARTER[k]} {q[k]}" for k in ("NW", "NE", "SW", "SE")) + ".",
          "",
          "SITES (terrain elevation angle within 3 km toward each direction, in degrees; smaller means a clearer view)"]
    for s in inst.sites:
        line = f"Site {s['id']}: east {s['x']:.2f} km, north {s['y']:.2f} km, ground at {s['elev']} m"
        if attrs:
            line += (f", {s['rel']:+d} m relative to the median of the area; angles " +
                     ", ".join(f"{DIRNAME[d]} {a:g}" for d, a in zip(P.DIRS, s["horizon"])))
        L.append(line)
    L += ["", "Note: more sensors never lower detection, and budget left over is lost."]
    typ = "<sensor letter>" if anon else "<sensor type>"
    L.append("Answer format: reason briefly, then end with exactly one line\n"
             '<answer>{"placements": [{"site": <site id>, "type": "' + typ + '"}, ...]}</answer>\n'
             "listing each placement once, sorted by site id, with a total cost within the budget.")
    return "\n".join(L)


def main():
    from . import mlx_common
    P.build_prompt = reworded_prompt
    mlx_common.build_prompt = reworded_prompt
    from . import eval_mlx
    eval_mlx.main()


if __name__ == "__main__":
    main()
