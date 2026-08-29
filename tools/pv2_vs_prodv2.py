"""Is the faithful public Producer V2 (~1487 mined) actually stronger than our
pv2_ap? Our pv2 lineage is a MODIFIED Producer V2 — if the mods regressed it, the
original is the better submission. 1v1 seat-swapped + 4p (both as candidate vs a
shared field)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iso_duel, iso_4p

AP = "bots/ns_pv2_ap/main.py"
PV2 = "bots/ns_pub_producerv2/main.py"
SEEDS12 = [1, 3, 7, 11, 21, 42, 99, 123, 256, 777, 2, 13]
FIELD_A = ["bots/ns_holdcombo/main.py", "bots/ns_intruder_1205/main.py", "bots/ns_swarm2/main.py"]
FIELD_B = ["bots/ns_mid25/main.py", "bots/ns_aggro2/main.py", "bots/ns_swarm2/main.py"]

print("=== 1v1: pv2_ap vs Producer V2 (seat-swapped, 24 games) ===")
aw, bw, dr, mg = iso_duel.run_match(AP, PV2, SEEDS12, workers=7)
tot = aw + bw + dr
print("  pv2_ap %dW / prodv2 %dW / %dD  ->  pv2_ap win %.0f%%  margin %+.0f" %
      (aw, bw, dr, 100 * aw / tot, mg))

print("=== 4p: each as candidate vs shared fields (48 games each) ===")
for fname, field in [("A", FIELD_A), ("B", FIELD_B)]:
    wap, rap = iso_4p.eval_cand(AP, field, SEEDS12, workers=7)
    wp2, rp2 = iso_4p.eval_cand(PV2, field, SEEDS12, workers=7)
    print("  field %s:  pv2_ap %.0f%% (rank %.2f)   |   prodv2 %.0f%% (rank %.2f)" %
          (fname, wap, rap, wp2, rp2))
