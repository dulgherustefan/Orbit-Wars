"""4p A/B for variable fleet sizing. Candidate = ns_pv2_vf (reads VF_ON/VF_BUF/VF_W).
Baseline VF_ON=0 == pv2_ap exactly. Two fields for generalization. Real local signal
(4p placement is locally predictive, unlike 1v1). win% = 1st-place finishes; lower
avgRank is better (rank 4 = eliminated/over-extended)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iso_4p

CAND = "bots/ns_pv2_vf/main.py"
FIELD_A = ["bots/ns_holdcombo/main.py", "bots/ns_intruder_1205/main.py", "bots/ns_swarm2/main.py"]
FIELD_B = ["bots/ns_mid25/main.py", "bots/ns_pub_producerv2/main.py", "bots/ns_aggro2/main.py"]
SEEDS = [1, 3, 7, 11, 21, 42, 99, 123, 256, 777, 2, 13]  # x4 seats = 48 games/config

CONFIGS = [
    ("baseline (VF off=pv2_ap)", {"VF_ON": "0"}),
    ("VF buf0 W12",             {"VF_ON": "1", "VF_BUF": "0"}),
    ("VF buf1 W12",             {"VF_ON": "1", "VF_BUF": "1"}),
    ("VF buf2 W12",             {"VF_ON": "1", "VF_BUF": "2"}),
    ("VF buf1 W8",              {"VF_ON": "1", "VF_BUF": "1", "VF_W": "8"}),
]


def run(label, field, env):
    for k in ("VF_ON", "VF_BUF", "VF_W"):
        os.environ.pop(k, None)
    for k, v in env.items():
        os.environ[k] = v
    win, rank = iso_4p.eval_cand(CAND, field, SEEDS, workers=7)
    print("  %-26s | %4.0f%%  rank %.2f" % (label, win, rank))


if __name__ == "__main__":
    print("=== FIELD A (holdcombo / intruder / swarm2), 48 games ===")
    for name, env in CONFIGS:
        run(name, FIELD_A, env)
    print("=== FIELD B (mid25 / producerv2 / aggro2), 48 games ===")
    for name, env in CONFIGS:
        run(name, FIELD_B, env)
