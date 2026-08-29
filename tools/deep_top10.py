"""DEEP top-10 strategy study: trajectory, peak-hold, and phase-by-phase behaviour.

The aggregate behaviour table (analyze_engagements) said we ~match top-10 on send%/
reinforce%/lpt. The memory says the real gap is DECISION QUALITY: top-10 hold their
peak (drop 8-18%) while we collapse (33%). This measures, per player and split by
WINNER vs loser:
  - expansion trajectory: peak planets, peak turn, final planets, DROP% from peak
  - phase behaviour (early <33% / mid 33-66% / late >66% of game): launches/turn,
    send%, reinforce-fraction  -> how their play SHIFTS across the game
  - ship efficiency: final ships / cumulative production (waste indicator)
Compares top-10 replays (data/replays_top10) vs OUR last submission (replays_intruder,
team "Hello San Francisco").
"""
from __future__ import annotations
import json, glob, os, math, statistics as st
from collections import defaultdict

OURS = "Hello San Francisco"
try:
    TOP_NAMES = set(json.load(open("data/top10_subs.json")).keys())
except Exception:
    TOP_NAMES = set()


def planets_owned(obs, pid):
    return sum(1 for p in (obs.get("planets") or []) if int(p[1]) == pid)


def ships_owned(obs, pid):
    pl = sum(float(p[5]) for p in (obs.get("planets") or []) if int(p[1]) == pid)
    fl = sum(float(f[6]) for f in (obs.get("fleets") or []) if int(f[1]) == pid)
    return pl + fl


def analyze_seat(steps, seat):
    nT = len(steps)
    traj, prod_cum = [], 0.0
    phase = {p: {"launches": 0, "turns": 0, "send": [], "reinf": 0, "atk": 0}
             for p in ("early", "mid", "late")}
    for ti, step in enumerate(steps):
        if seat >= len(step):
            continue
        obs = step[seat].get("observation") or {}
        planets = obs.get("planets") or []
        if not planets:
            continue
        traj.append(planets_owned(obs, seat))
        prod_cum += sum(float(p[6]) for p in planets if int(p[1]) == seat)
        ph = "early" if ti < nT / 3 else ("mid" if ti < 2 * nT / 3 else "late")
        phase[ph]["turns"] += 1
        pby = {int(p[0]): p for p in planets}
        for launch in (step[seat].get("action") or []):
            frm, ang, n = int(launch[0]), float(launch[1]), float(launch[2])
            phase[ph]["launches"] += 1
            src = pby.get(frm)
            if src and float(src[5]) > 0:
                phase[ph]["send"].append(min(1.0, n / float(src[5])))
            # classify reinforce vs attack by nearest planet along heading
            if src:
                sx, sy = float(src[2]), float(src[3]); best, bd = None, 1e9
                for p in planets:
                    if int(p[0]) == frm:
                        continue
                    pa = math.atan2(float(p[3]) - sy, float(p[2]) - sx)
                    if abs((pa - ang + math.pi) % (2 * math.pi) - math.pi) < 0.4:
                        dd = math.hypot(float(p[2]) - sx, float(p[3]) - sy)
                        if dd < bd:
                            bd, best = dd, p
                if best is not None:
                    if int(best[1]) == seat: phase[ph]["reinf"] += 1
                    else: phase[ph]["atk"] += 1
    if not traj:
        return None
    peak = max(traj); peak_turn = traj.index(peak); final = traj[-1]
    drop = (peak - final) / peak if peak > 0 else 0.0
    final_ships = ships_owned(steps[-1][seat].get("observation") or {}, seat) if seat < len(steps[-1]) else 0
    return {"peak": peak, "peak_turn_frac": peak_turn / max(len(traj), 1), "final": final,
            "drop": drop, "eff": final_ships / max(prod_cum, 1), "phase": phase}


def collect(globpat, name_filter):
    """name_filter(names)->list of (seat, name, won). Returns winners-agg, losers-agg."""
    W, L = defaultdict(list), defaultdict(list)
    for f in sorted(glob.glob(globpat)):
        d = json.load(open(f))
        names = d.get("info", {}).get("TeamNames", [])
        rew = d.get("rewards") or []
        steps = d["steps"]
        for seat, won in name_filter(names, rew):
            r = analyze_seat(steps, seat)
            if r is None:
                continue
            tgt = W if won else L
            tgt["peak"].append(r["peak"]); tgt["drop"].append(r["drop"])
            tgt["peak_turn_frac"].append(r["peak_turn_frac"]); tgt["eff"].append(r["eff"])
            for ph in ("early", "mid", "late"):
                P = r["phase"][ph]
                if P["turns"]:
                    tgt[f"lpt_{ph}"].append(P["launches"] / P["turns"])
                tot = P["reinf"] + P["atk"]
                if tot:
                    tgt[f"reinf_{ph}"].append(P["reinf"] / tot)
                if P["send"]:
                    tgt[f"send_{ph}"].append(st.mean(P["send"]))
    return W, L


def top_filter(names, rew):
    out = []
    for i, n in enumerate(names):
        if n in TOP_NAMES:
            won = bool(rew) and rew[i] == max(rew) and rew.count(max(rew)) == 1
            out.append((i, won))
    return out


def ours_filter(names, rew):
    out = []
    for i, n in enumerate(names):
        if n == OURS:
            won = bool(rew) and rew[i] == max(rew) and rew.count(max(rew)) == 1
            out.append((i, won))
    return out


def m(xs, pct=False):
    if not xs: return "  --"
    return f"{st.mean(xs)*100:5.0f}%" if pct else f"{st.mean(xs):5.1f}"


def show(label, agg):
    if not agg.get("peak"):
        print(f"{label:<18} (no games)"); return
    print(f"{label:<18} n={len(agg['peak']):>2}  peak={m(agg['peak'])}  "
          f"peakTurn={m(agg['peak_turn_frac'],1)}  final={m(agg['final']) if agg.get('final') else m(agg['peak'])}  "
          f"DROP={m(agg['drop'],1)}  eff={m(agg['eff'])}")
    for ph in ("early", "mid", "late"):
        print(f"    {ph:<5}: lpt={m(agg.get('lpt_'+ph,[]))}  send={m(agg.get('send_'+ph,[]),1)}  "
              f"reinf={m(agg.get('reinf_'+ph,[]),1)}")


if __name__ == "__main__":
    tW, tL = collect("data/replays_top10/*.json", top_filter)
    oW, oL = collect("data/replays_intruder/*.json", ours_filter)
    print("=== DEEP TOP-10 STRATEGY STUDY (peak-hold + phase behaviour) ===\n")
    print("metric key: peak=max planets, peakTurn=when peak (frac of game), DROP=(peak-final)/peak,")
    print("            eff=final_ships/cum_production, lpt=launches/turn, send=%garrison, reinf=%launches defensive\n")
    show("TOP10 winners", tW)
    show("TOP10 losers", tL)
    show("OURS winners", oW)
    show("OURS losers", oL)
