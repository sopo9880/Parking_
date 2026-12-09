
"""Causal event ledger shared by three camera-local moving-track streams."""
from collections import defaultdict
from itertools import combinations

import numpy as np

WAIT = 20
MAX_LINK_GAP = 8
SYNC_MIN = .87
AMBIGUITY_MARGIN = .08
STATES = ("NEW", "MOVING", "CROSS_CAMERA", "OCCLUDED", "LOST_ALL",
          "PARKED", "RETURNED", "UNKNOWN")


def looks(a, b):
    if a["class"] != b["class"] or not a["appearance"] or not b["appearance"]:
        return None
    return float(np.abs(np.subtract(a["appearance"], b["appearance"])).sum() / 2)


def association(a, b):
    """Score only paired timing/motion evidence or geometrically local reacquisition."""
    appearance = looks(a, b)
    if appearance is None or appearance > .28:
        return None
    if a["camera"] == b["camera"]:
        old, new = sorted((a, b), key=lambda x: x["first"])
        gap = new["first"] - old["last"]
        if old["reason"] != "LOST" or not 0 < gap <= MAX_LINK_GAP:
            return None
        if old["origin_zone"] == "P" and new["origin_zone"] == "P":
            return None
        width = max(old["width"], new["start_width"], 14)
        displacement = np.subtract(new["start_xy"], old["xy"])
        distance = np.linalg.norm(displacement) / width
        if distance > .55 or min(old["width"], new["start_width"]) / width < .58:
            return None
        if not (old["outward"] and new["inward"]) and distance > .30:
            return None
        return .65 - .3 * distance - .35 * appearance
    a_speed, b_speed = a["speeds"], b["speeds"]
    candidates = []
    for lag in range(-2, 3):
        samples = [(value, b_speed.get(str(int(key) + lag))) for key, value in a_speed.items()]
        samples = [(x, y) for x, y in samples if y is not None]
        if len(samples) < 8:
            continue
        x, y = np.array(samples).T
        if min(x.std(), y.std()) < .08 or ((x > .20) & (y > .20)).sum() < 4:
            continue
        corr = float(np.corrcoef(x, y)[0, 1])
        # Independent camera axes can be reversed. Compare acceleration timing
        # and bounded motion bursts, and reserve image direction for each portal.
        if corr >= SYNC_MIN:
            candidates.append(corr - .35 * appearance)
    return max(candidates, default=None)


class EventManager:
    def __init__(self, state=None):
        self.data = state if state is not None else {
            "next_id": 0, "tracks": {}, "owners": {}, "groups": {}, "ledger": [],
            "states": [], "links": [], "candidates": [], "last_tick": -1,
        }

    def add_track(self, key, item):
        d = self.data
        identity = str(d["next_id"] + 1)
        d["next_id"] += 1
        d["owners"][key] = identity
        d["groups"][identity] = {"members": [key], "status": None, "since": item["first"]}

    def mark(self, group, setting, t):
        state = self.data["groups"][group]
        if state["status"] != setting:
            state["status"] = setting
            self.data["states"].append({"t": t, "incident": group, "state": setting})

    def pending(self, group, delta=None):
        return [row for row in self.data["ledger"]
                if row["incident"] == group and row["reversed_s"] is None
                and (delta is None or delta == row["delta"])]

    def propose(self, group, delta, t, item):
        if self.pending(group, delta):
            return
        self.data["ledger"].append({"id": len(self.data["ledger"]) + 1, "incident": group,
                                    "delta": delta, "t": t, "accept_s": t + WAIT,
                                    "observed_s": item["first"] if delta > 0 else item["last"],
                                    "reversed_s": None, "reason": None, "camera": item["camera"],
                                    "local_track": item["local_track"]})

    @staticmethod
    def reverse(row, t, reason, related):
        row.update(reversed_s=t, reason=reason, correction_tracks=list(related))

    def compatible(self, left, right):
        d = self.data
        members = d["groups"]
        for i in members[left]["members"]:
            for j in members[right]["members"]:
                a, b = d["tracks"][i], d["tracks"][j]
                if a["camera"] == b["camera"] and max(a["first"], b["first"]) <= min(a["last"], b["last"]):
                    return False
        return True

    def merge(self, a, b, t, score):
        d = self.data
        left, right = sorted((d["owners"][a], d["owners"][b]), key=int)
        members = d["groups"]
        if left == right or not self.compatible(left, right):
            return
        old_states = {members[left]["status"], members[right]["status"]}
        members[left]["members"].extend(members[right]["members"])
        members[left]["since"] = min(members[left]["since"], members[right]["since"])
        for key in members[right]["members"]:
            d["owners"][key] = left
        for row in d["ledger"]:
            if row["incident"] == right:
                row["incident"] = left
        del members[right]
        self.data["links"].append({"t": t, "tracks": [a, b], "score": score})
        same = d["tracks"][a]["camera"] == d["tracks"][b]["camera"]
        # On either a same-view return or a cross-view continuation, undo
        # losses only if there is observation later than their last witness.
        latest = max(d["tracks"][a]["last"], d["tracks"][b]["last"])
        for row in self.pending(left, -1):
            if latest > row["observed_s"]:
                self.reverse(row, t, "continued_observation", (a, b))
        for row in self.pending(left, -1)[1:]+[r for r in self.pending(left, 1)[1:] if r["reversed_s"] is None]:
            self.reverse(row, t, "duplicate_movement", (a, b))
        if old_states.intersection({"LOST_ALL", "OCCLUDED"}) or same:
            self.mark(left, "RETURNED", t)
        elif d["tracks"][a]["camera"] != d["tracks"][b]["camera"]:
            self.mark(left, "CROSS_CAMERA", t)

    def connect(self, t):
        d = self.data
        scores = defaultdict(list)
        relevant = [key for key,item in d["tracks"].items()
                    if item["reason"] != "STILL" and t - item["last"] <= MAX_LINK_GAP]
        for a, b in combinations(relevant, 2):
            if d["owners"][a] == d["owners"][b]:
                continue
            left, right = d["tracks"][a], d["tracks"][b]
            # A currently observed segment must support a new link.
            if max(left["last"], right["last"]) != t:
                continue
            value = association(left, right)
            if value is not None:
                scores[a].append((value, b))
                scores[b].append((value, a))
        best = {}
        for key, candidates in scores.items():
            candidates.sort(reverse=True)
            if len(candidates) == 1 or candidates[0][0] - candidates[1][0] >= AMBIGUITY_MARGIN:
                best[key] = candidates[0]
        d["candidates"] = [{"track": key, "options": candidates} for key, candidates in sorted(scores.items())]
        for a, (value, b) in sorted(best.items()):
            if a < b and b in best and best[b][1] == a:
                self.merge(a, b, t, value)

    def step(self, t, updates):
        d = self.data
        if t <= d["last_tick"]:
            raise ValueError("Observation time must strictly advance")
        for key, item in updates.items():
            if item["first"] > item["last"] or item["last"] > t:
                raise ValueError("Observation contains future or invalid timestamps")
            if key not in d["owners"]:
                self.add_track(key, item)
                self.mark(d["owners"][key], "NEW", t)
            d["tracks"][key] = item
        self.connect(t)
        for identity, group in list(d["groups"].items()):
            items = [d["tracks"][key] for key in group["members"]]
            current = [item for item in items if item["last"] == t and not item["reason"]]
            latest = max(items, key=lambda item: item["last"])
            if current:
                # A view rooted in a known parking row overrides a newly
                # emerging view of that same movement.
                internal = any(item["origin_zone"] == "P" and item["first"] <= group["since"] + 2
                               for item in items)
                if internal:
                    for row in self.pending(identity, 1):
                        self.reverse(row, t, "known_internal_origin", group["members"])
                entrants = [i for i in current if i["inward"] and i["aisle"]]
                if entrants and not internal:
                    self.propose(identity, 1, t, min(entrants, key=lambda i: i["first"]))
                if not any(s["t"] == t and s["incident"] == identity and s["state"] in
                           ("RETURNED", "CROSS_CAMERA") for s in d["states"][-len(items)-6:]):
                    self.mark(identity, "MOVING", t)
            elif any(not i["reason"] for i in items):
                self.mark(identity, "OCCLUDED", t)
            elif latest["reason"] == "STILL" and latest["zone"] == "P":
                self.mark(identity, "PARKED", t)
            elif latest["reason"] == "LOST" and latest["outward"] and latest["aisle"]:
                if group["status"] != "LOST_ALL":
                    self.mark(identity, "LOST_ALL", t)
                    self.propose(identity, -1, t, latest)
            else:
                self.mark(identity, "UNKNOWN", t)
            if all(i["reason"] for i in items) and (
                group["status"] == "PARKED" or t - latest["last"] > MAX_LINK_GAP + WAIT
            ):
                for key in group["members"]:
                    del d["tracks"][key]
                    del d["owners"][key]
                del d["groups"][identity]
        d["last_tick"] = t

    def counts(self, t):
        return [18 + sum(row["delta"] for row in self.data["ledger"]
                         if row[due] <= t and (row["reversed_s"] is None or row["reversed_s"] > t))
                for due in ("t", "accept_s")]
