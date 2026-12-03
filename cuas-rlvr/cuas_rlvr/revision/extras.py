"""Smaller checks: region-B overlap with training, quality by target altitude, terrain descriptors, matrix timing."""
import glob, sys, time
from .common import *
def overlap():
    from shapely.geometry import Polygon
    poly = lambda m: Polygon([(p[1], p[0]) for p in m["roi"]])
    js = lambda sp: [json.load(open(f)) for f in sorted(glob.glob(f"{DATA}/{sp}-*.json")) if not f.endswith(".ref.json")]
    train = [poly(m) for m in js("train")]
    ov = [m["iid"] for m in js("test_terrain") if any(poly(m).intersects(t) and poly(m).intersection(t).area > 0 for t in train)]
    sp = "test_terrain"; g = base(sp, "geometric_complete"); keep = [i for i in sorted(g) if i not in ov]
    print("overlapping regions:", ov)
    for n, tag in PL.items():
        ids, runs = seed_runs(tag, sp); m = {i: np.mean([r[i] for r in runs]) for i in ids}
        print(n, round(np.mean([m[i] for i in ids]), 3), round(np.mean([m[i] for i in keep]), 3), [round(x, 3) for x in paired([m[i] for i in keep], [g[i] for i in keep])])
def altitude():
    alt = {i: json.load(open(f"{DATA}/{i}.json"))["alt"] for sp in SPLITS for i in base(sp, "geometric_complete")}
    M = {"Completed heuristic": {i: v for sp in SPLITS for i, v in base(sp, "geometric_complete").items()}}
    for n, tag in PL.items():
        M[n] = {}
        for sp in SPLITS:
            ids, runs = seed_runs(tag, sp); M[n].update({i: float(np.mean([r[i] for r in runs])) for i in ids})
    for n, d in M.items():
        print(f"{n:22s}", {a: round(float(np.mean([d[i] for i in d if alt[i] == a])), 3) for a in (60, 90, 120)})
def terrain():
    import cuas_gym.instances as I
    from cuas_gym.instances import _Local
    from cuas_gym.physics.terrain import sample
    for folder, split, reg in [(DATA, "train", "A"), (DATA, "test_terrain", "B"), (TILE2, "test_tile2", "C")]:
        rows = []
        for f in sorted(glob.glob(f"{folder}/{split}-*.json")):
            if f.endswith(".ref.json"): continue
            m = json.load(open(f)); pr = _Local(*m["center"]); xs = np.linspace(-6000, 6000, 41); gx, gy = np.meshgrid(xs, xs)
            z = sample([I.tile(reg)], *pr.inv(gx.ravel(), gy.ravel())).reshape(gx.shape)
            sl = np.degrees(np.arctan(np.hypot(np.gradient(z, 300.0, axis=1), np.gradient(z, 300.0, axis=0))))
            rows.append((np.nanmean(z), np.nanpercentile(z, 95) - np.nanpercentile(z, 5), np.nanmean(sl)))
        r = np.array(rows); print(split, "elevation %.0f m, 5-95%% spread %.0f m, slope %.1f deg" % tuple(r.mean(0)))
def timing():
    from cuas_gym.cli import load
    from .sensitivity import recompute
    for cell in (300.0, 150.0, 90.0, 30.0):
        ts = []
        for k in (range(5) if cell >= 90 else range(2)):
            inst, v = load(DATA, f"test_id-{k:06d}"); t = time.time(); recompute(inst, cell=cell); ts.append(time.time() - t)
        print(f"cell {cell:.0f} m: {np.mean(ts):.2f} s per matrix (one core)")
for f in (sys.argv[1:] or ["overlap", "altitude", "terrain", "timing"]): globals()[f]()
