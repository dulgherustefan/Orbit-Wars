import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iso_4p, iso_duel
FIELDS = {
 "A": ["bots/ns_holdcombo/main.py","bots/ns_intruder_1205/main.py","bots/ns_swarm2/main.py"],
 "B": ["bots/ns_mid25/main.py","bots/ns_pub_producerv2/main.py","bots/ns_aggro2/main.py"],
 "C": ["bots/ns_pub_hellburner/main.py","bots/ns_pub_imstronger/main.py","bots/ns_holdgate1/main.py"],
}
SEEDS=[1,3,7,11,21,42,99,123,256,777]
CANDS={
 "pv2_apb (current best)":"bots/ns_pv2_apb/main.py",
 "FINAL_ULTRA":"bots/ns_nb_FINAL_ULTRA_EVERYTHING/main.py",
 "vultra":"bots/ns_nb_vultra/main.py",
 "slopelock":"bots/ns_nb_slopelock/main.py",
}
if __name__=="__main__":
    for k in ("VF_ON","AP4_BETA"): os.environ.pop(k,None)
    os.environ["VF_ON"]="0"; os.environ["AP4_BETA"]="4"  # only affects pv2_apb? no, only ns_pv2_vf reads it; harmless
    print("=== 4p first-place win%% / rank (10 seeds x4 = 40 games/cell) ===")
    print("%-24s | %-12s | %-12s | %-12s | avg"%("candidate","field A","field B","field C"))
    for name,c in CANDS.items():
        rs={}
        for fn,f in FIELDS.items():
            rs[fn]=iso_4p.eval_cand(c,f,SEEDS,workers=6)
        avg=sum(rs[fn][0] for fn in rs)/3
        print("%-24s | %3.0f%% r%.2f | %3.0f%% r%.2f | %3.0f%% r%.2f | %4.1f"%(name,rs["A"][0],rs["A"][1],rs["B"][0],rs["B"][1],rs["C"][0],rs["C"][1],avg))
    print("\n=== 1v1 head-to-head vs pv2_apb (seat-swapped 16g; NOTE: 1v1 local is ANTI-PREDICTIVE) ===")
    for name,c in CANDS.items():
        if "apb" in name: continue
        aw,bw,dr,mg=iso_duel.run_match(c,"bots/ns_pv2_apb/main.py",SEEDS[:8],workers=6)
        print("  %-14s vs pv2_apb: new %dW / apb %dW / %dD  margin %+.0f"%(name,aw,bw,dr,mg))
