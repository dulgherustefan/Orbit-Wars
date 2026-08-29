"""Final confirmation: do beta4 / roi1.0 (the only 2-field-positive-ish 4p configs)
hold up on a THIRD field with more seeds? A credible candidate must beat baseline on
>=2 of 3 diverse fields. Otherwise the field-A win was overfit noise."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iso_4p

CAND = "bots/ns_pv2_vf/main.py"
FIELDS = {
    "A": ["bots/ns_holdcombo/main.py", "bots/ns_intruder_1205/main.py", "bots/ns_swarm2/main.py"],
    "B": ["bots/ns_mid25/main.py", "bots/ns_pub_producerv2/main.py", "bots/ns_aggro2/main.py"],
    "C": ["bots/ns_pub_hellburner/main.py", "bots/ns_pub_imstronger/main.py", "bots/ns_holdgate1/main.py"],
}
SEEDS = [1, 3, 7, 11, 21, 42, 99, 123, 256, 777, 2, 13]  # x4 = 48 games/config/field

CONFIGS = [
    ("baseline",      {}),
    ("beta4",         {"AP4_BETA": "4"}),
    ("roi1.0",        {"AP4_ROI": "1.0"}),
    ("beta4 roi1.0",  {"AP4_BETA": "4", "AP4_ROI": "1.0"}),
]
KEYS = ["AP4_ROI", "AP4_BETA"]


def run(field, env):
    os.environ["VF_ON"] = "0"
    for k in KEYS:
        os.environ.pop(k, None)
    for k, v in env.items():
        os.environ[k] = v
    return iso_4p.eval_cand(CAND, field, SEEDS, workers=7)


if __name__ == "__main__":
    base = {}
    print("config          |  A win/rank   |  B win/rank   |  C win/rank   | fields beating base")
    rows = {}
    for name, env in CONFIGS:
        r = {fn: run(f, env) for fn, f in FIELDS.items()}
        rows[name] = r
        if name == "baseline":
            base = {fn: r[fn][0] for fn in FIELDS}
        nbeat = sum(1 for fn in FIELDS if r[fn][0] > base[fn]) if name != "baseline" else 0
        cells = "  | ".join("%4.0f%% r%.2f" % (r[fn][0], r[fn][1]) for fn in ("A", "B", "C"))
        print("%-15s | %s | %s" % (name, cells, ("" if name == "baseline" else f"{nbeat}/3")))
