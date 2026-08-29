"""Monotonicity check: if beta 3.5/4/4.5/5 ALL beat baseline (beta3) across 3 fields,
it's a real discipline gradient, not a noise spike at 4.0. Strong evidence for transfer."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iso_4p

CAND = "bots/ns_pv2_vf/main.py"
FIELDS = {
    "A": ["bots/ns_holdcombo/main.py", "bots/ns_intruder_1205/main.py", "bots/ns_swarm2/main.py"],
    "B": ["bots/ns_mid25/main.py", "bots/ns_pub_producerv2/main.py", "bots/ns_aggro2/main.py"],
    "C": ["bots/ns_pub_hellburner/main.py", "bots/ns_pub_imstronger/main.py", "bots/ns_holdgate1/main.py"],
}
SEEDS = [1, 3, 7, 11, 21, 42, 99, 123, 256, 777, 2, 13]  # x4 = 48 games/cell

BETAS = ["3.0", "3.5", "4.0", "4.5", "5.0"]


def run(field, beta):
    os.environ["VF_ON"] = "0"
    os.environ.pop("AP4_BETA", None)
    if beta != "3.0":
        os.environ["AP4_BETA"] = beta
    return iso_4p.eval_cand(CAND, field, SEEDS, workers=7)


if __name__ == "__main__":
    print("beta  |   A win/rank  |   B win/rank  |   C win/rank  |  avg win")
    for b in BETAS:
        r = {fn: run(f, b) for fn, f in FIELDS.items()}
        avg = sum(r[fn][0] for fn in FIELDS) / 3
        cells = "  | ".join("%4.0f%% r%.2f" % (r[fn][0], r[fn][1]) for fn in ("A", "B", "C"))
        tag = "  (baseline)" if b == "3.0" else ""
        print("%-5s | %s | %5.1f%%%s" % (b, cells, avg, tag))
