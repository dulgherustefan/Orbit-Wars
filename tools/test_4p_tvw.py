"""Confirm the tvw gain: higher values, more seeds, and a SECOND field (generalization)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iso_4p

CAND = "bots/ns_ap4/main.py"
FIELD_A = ["bots/ns_holdcombo/main.py", "bots/ns_intruder_1205/main.py", "bots/ns_spray/main.py"]
FIELD_B = ["bots/ns_mid25/main.py", "bots/ns_swarm2/main.py", "bots/ns_pub_producerv2/main.py"]
SEEDS = [1, 3, 7, 11, 21, 42, 99, 123, 256, 777, 2, 13]  # x4 = 48 games

def run(label, field, env):
    for k in ("AP4_TVW", "AP4_HGW"):
        os.environ.pop(k, None)
    for k, v in env.items():
        os.environ[k] = v
    win, rank = iso_4p.eval_cand(CAND, field, SEEDS, workers=7)
    print("%-22s | %4.0f%%  %.2f" % (label, win, rank))

print("=== FIELD A (holdcombo/intruder/spray), 48 games ===")
run("baseline tvw8", FIELD_A, {})
run("tvw20", FIELD_A, {"AP4_TVW": "20"})
run("tvw30", FIELD_A, {"AP4_TVW": "30"})
run("tvw20 hgw1.5", FIELD_A, {"AP4_TVW": "20", "AP4_HGW": "1.5"})
print("=== FIELD B (mid25/swarm2/producerv2) — generalization, 48 games ===")
run("baseline tvw8", FIELD_B, {})
run("tvw20", FIELD_B, {"AP4_TVW": "20"})
run("tvw30", FIELD_B, {"AP4_TVW": "30"})
