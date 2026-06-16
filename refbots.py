"""Reference opponents for robustness testing."""
import math

def sniper(obs):
    """Starter-kit nearest-planet sniper."""
    moves = []
    player = obs.get("player", 0) if isinstance(obs, dict) else obs.player
    raw = obs.get("planets", []) if isinstance(obs, dict) else obs.planets
    planets = [list(p) for p in raw]
    mine = [p for p in planets if p[1] == player]
    targets = [p for p in planets if p[1] != player]
    if not targets:
        return moves
    for m in mine:
        nearest = min(targets, key=lambda t: math.hypot(m[2]-t[2], m[3]-t[3]))
        need = nearest[5] + 1
        if m[5] >= need:
            ang = math.atan2(nearest[3]-m[3], nearest[2]-m[2])
            moves.append([m[0], ang, int(need)])
    return moves

def randomish(obs):
    """Send half of each owned planet's ships toward a random other planet."""
    import random
    moves = []
    player = obs.get("player", 0) if isinstance(obs, dict) else obs.player
    raw = obs.get("planets", []) if isinstance(obs, dict) else obs.planets
    planets = [list(p) for p in raw]
    mine = [p for p in planets if p[1] == player]
    others = [p for p in planets if p[1] != player]
    if not others:
        return moves
    for m in mine:
        if m[5] < 4:
            continue
        t = random.choice(others)
        ang = math.atan2(t[3]-m[3], t[2]-m[2])
        moves.append([m[0], ang, int(m[5] // 2)])
    return moves
