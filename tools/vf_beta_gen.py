"""Generalization test: does beta4 hold on UNSEEN fields (not the A/B/C it was tuned on)?
The real overfit check. Field D = 3 opponents never used in tuning."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iso_4p
CAND = "bots/ns_pv2_vf/main.py"
FIELDS = {
    "D (unseen: dec_defhg/exp48/pv2_opp)": ["bots/ns_dec_defhg/main.py", "bots/ns_pub_exp48/main.py", "bots/ns_pv2_opp/main.py"],
    "E (mixed: holdcombo/aggro2/exp48)":   ["bots/ns_holdcombo/main.py", "bots/ns_aggro2/main.py", "bots/ns_pub_exp48/main.py"],
}
SEEDS = [1,3,7,11,21,42,99,123,256,777,2,13,5,17,33,88]  # x4 = 64 games/cell
def run(field, beta):
    os.environ["VF_ON"]="0"; os.environ.pop("AP4_BETA",None)
    if beta!="3.0": os.environ["AP4_BETA"]=beta
    return iso_4p.eval_cand(CAND, field, SEEDS, workers=7)
if __name__=="__main__":
    for fn,f in FIELDS.items():
        wb,rb=run(f,"3.0"); w4,r4=run(f,"4.0")
        print("%-38s baseline %2.0f%% r%.2f  ->  beta4 %2.0f%% r%.2f  (%+.0f%%)"%(fn,wb,rb,w4,r4,w4-wb))
