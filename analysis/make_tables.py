"""Recompute the success counts in the paper's tables from results/episodes.json.

    python analysis/make_tables.py

Every number is a count of successes out of 50 paired episodes (episodes 1-50).
Some configurations were run on two hosts (machine A and B). The simulator is not
bit-reproducible across hosts, so the two runs can differ by a few episodes. Unless a
table says otherwise, the first complete run in the order (A, B) is used. The RQ1
baking-tray rows use B, and the transfer table uses A for both arms (one paired set).
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = {}
for r in json.load(open(os.path.join(HERE, "..", "results", "episodes.json")))["runs"]:
    RUNS[(r["run"], r["machine"])] = r["episodes"]

FAULTS = ["stuck_value", "bias_drift", "site_loss", "taxel_dropout",
          "saturation", "latency", "hysteresis", "crosstalk"]
HELDOUT = {"stuck_value", "saturation", "latency", "hysteresis"}


def n(run, order=("A", "B")):
    """Successes in the first complete (50-episode) run of `run`, else in its longest run."""
    cands = [RUNS[(run, m)] for m in order if (run, m) in RUNS]
    if not cands:
        return None
    full = [e for e in cands if len(e) == 50]
    eps = full[0] if full else max(cands, key=len)
    return sum(eps.values())


def fmt(v, w=3):
    return " " * (w - 2) + "--" if v is None else f"{v:{w}d}"


def rq1():
    print("Table RQ1: clean successes, tac / no-touch")
    rows = [("milk box", "DeCAL", "rq2cl_decal_clean_s0", "rq2cl_decal_notac_clean_s0", ("A", "B")),
            ("milk box", "ViTacFormer", "t26_milk_tac_e100_upagg", "t26_milk_notac_e100_upagg", ("A", "B")),
            ("milk box", "T-Rex", "trex_tac_rq1", "trex_notac_rq1", ("A", "B"))]
    for st in ("gelatin", "brush"):
        for p, k in (("DeCAL", "decal"), ("ViTacFormer", "vitac")):
            rows.append((st, p, f"t32{st}_{k}_tac_clean_s0", f"t32{st}_{k}_notac_clean_s0", ("B", "A")))
    for st, p, tac, notac, order in rows:
        print(f"  {st:9s}{p:12s}{fmt(n(tac, order))} {fmt(n(notac, order))}")


def rq2():
    print("\nTable RQ2: milk box, successes by fault and severity s=1/3/5 (+ = held out from FA)")
    pols = (("DeCAL", "rq2cl_decal", "rq2cl_decal_clean_s0"),
            ("ViTacFormer", "rq2cl_vitac", "t26_milk_tac_e100_upagg"),
            ("T-Rex", "rq2cl_trex", "trex_tac_rq1"))
    print(f"  {'':16s}" + "".join(f"{p:>15s}" for p, _, _ in pols))
    print(f"  {'clean':16s}" + "".join(f"{n(c):15d}" for _, _, c in pols))
    for f in FAULTS:
        name = f + (" +" if f in HELDOUT else "")
        print(f"  {name:16s}" + "".join("    " + " ".join(fmt(n(f"{pre}_{f}_s{s}")) for s in (1, 3, 5))
                                         for _, pre, _ in pols))


RQ3_COLS = {  # method -> run-name pattern
    "Orig": "rq2cl_decal_{f}_s{s}",
    "Filter": "filt_decal_{f}_s{s}",
    "FA-0.5": "rq2cl_decal_faug_{f}_s{s}",
    "FA-0.8": "rq2cl_decal_faug_p08_{f}_s{s}",
    "Torque": "filt_decal_{f}_s{s}_always",
    "TVCG": "filt_decal_{f}_s{s}_gatelatch",
}
RQ3_ROWS = [("clean", "clean", 0), ("stuck_value", "stuck_value", 5), ("saturation", "saturation", 5),
            ("latency", "latency", 5), ("hysteresis", "hysteresis", 5), ("bias_drift", "bias_drift", 5),
            ("bias_drift s=3", "bias_drift", 3), ("site_loss", "site_loss", 5),
            ("taxel_dropout", "taxel_dropout", 5), ("crosstalk", "crosstalk", 5)]


def rq3():
    print("\nTable RQ3: DeCAL, milk box, s=5 unless noted")
    print(f"  {'':16s}" + "".join(f"{c:>8s}" for c in RQ3_COLS))
    vals = {}
    for label, f, s in RQ3_ROWS:
        vals[label] = {c: n(p.format(f=f, s=s)) for c, p in RQ3_COLS.items()}
        print(f"  {label:16s}" + "".join(fmt(v, 8) for v in vals[label].values()))
    seven = [f for f in FAULTS if f != "bias_drift"]
    means = {c: sum(vals[f][c] for f in seven) / len(seven) for c in RQ3_COLS}
    print(f"  {'mean, 7 faults':16s}" + "".join(f"{m:8.1f}" for m in means.values()))
    print(f"  {'  as % of 50':16s}" + "".join(f"{2 * m:7.0f}%" for m in means.values()))


def transfer():
    print("\nTable transfer: Orig -> TVCG, s=5, one paired set on machine A")
    sets = (("ViTacFormer milk", "milk_vitac_tac", "milk_vitac_gl"),
            ("DeCAL gelatin", "t32gelatin_decal_tac", "t32gelatin_decal_gl"),
            ("DeCAL brush", "t32brush_decal_tac", "t32brush_decal_gl"))
    print(f"  {'':16s}" + "".join(f"{s:>18s}" for s, _, _ in sets))
    for f in ["clean"] + FAULTS:
        s = 0 if f == "clean" else 5
        cells = [f"{n(f'{a}_{f}_s{s}', ('A',)):>12d} -> {n(f'{b}_{f}_s{s}', ('A',)):2d}" for _, a, b in sets]
        print(f"  {f:16s}" + "".join(cells))


def extras():
    print("\nText and appendix numbers (DeCAL, milk box unless noted)")
    for tag, label in (("tqn0505", "0.5"), ("tqn1010", "1.0")):
        c, st, bd = (n(f"filt_decal_{x}_{tag}_gatelatch") for x in ("clean_s0", "stuck_value_s5", "bias_drift_s5"))
        print(f"  TVCG, torque noise {label} x spread: clean {c}, stuck s5 {st}, bias s5 {bd}")
    for f in ("stuck_value", "bias_drift"):
        print(f"  {f} s1: Orig {n(f'rq2cl_decal_{f}_s1')} -> TVCG {n(f'filt_decal_{f}_s1_gatelatch')}")
    for f in ("stuck_value", "site_loss"):
        print(f"  {f} s3: Orig {n(f'rq2cl_decal_{f}_s3')}, Filter {n(f'filt_decal_{f}_s3')}, "
              f"TVCG {n(f'filt_decal_{f}_s3_gatelatch')}, zero fill {n(f'filt_decal_{f}_s3_zero')}, "
              f"oracle flag {n(f'filt_decal_{f}_s3_oracle')}")
    print(f"  recalibration rule: clean {n('filt_decal_clean_s0_recal')}, "
          f"stuck s3 {n('filt_decal_stuck_value_s3_recal')}, bias s3 {n('filt_decal_bias_drift_s3_recal')}")
    print(f"  oracle flag: stuck s5 {n('filt_decal_stuck_value_s5_oracle')}, "
          f"bias s3 {n('filt_decal_bias_drift_s3_oracle')} (42 episodes)")
    print(f"  all pads zero (site loss s5): milk {n('rq2cl_decal_site_loss_s5')}, "
          f"brush {n('t32brush_decal_tac_site_loss_s5', ('A',))}")


if __name__ == "__main__":
    rq1()
    rq2()
    rq3()
    transfer()
    extras()
