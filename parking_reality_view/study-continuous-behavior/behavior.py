"""Causal action extraction, camera-local relational evidence and conservative linkage."""
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
from statistics import mean

import numpy as np


@dataclass(frozen=True)
class Action:
    t: float
    kind: str
    duration: float


def actions(samples):
    """Emit completed transitions at their availability time, including STOP duration."""
    result = []
    window = []
    stopped = None
    for t, sample in sorted(samples.items()):
        velocity, speed, rotation, scale, gap = sample
        if gap > .5:
            result.append(Action(t, "RETURN", gap))
            window.clear()
            stopped = None
            continue
        if window and t-window[-1][0] > .51:
            window.clear()
            stopped = None
        window.append((t, velocity, speed, rotation, scale))
        window = window[-4:]
        if len(window) < 4:
            continue
        s = [step[2] for step in window]
        before, after = mean(s[:2]), mean(s[2:])
        kind, duration = None, 1.
        if before >= .20 and max(s[2:]) <= .10:
            stopped = t-.5
            kind = "STOP"
        elif min(s[2:]) >= .20 and max(s[:2]) <= .10:
            kind = "START" if stopped is None else "RESUME"
            duration = 1. if stopped is None else t-stopped
            stopped = None
        elif min(before,after) >= .15:
            v1 = np.mean([step[1] for step in window[:2]], axis=0)
            v2 = np.mean([step[1] for step in window[2:]], axis=0)
            cos = float(v1@v2)/(float(np.linalg.norm(v1)*np.linalg.norm(v2))+1e-9)
            if cos < -.75:
                kind = "REVERSAL"
            elif cos < .50 or abs(sum(step[3] for step in window[2:])) >= 24:
                kind = "TURN"
            elif after >= max(.28, 1.7*before):
                kind = "ACCEL"
            elif before >= max(.28, 1.7*after):
                kind = "DECEL"
        if kind and (not result or kind != result[-1].kind or t-result[-1].t >= 2.):
            result.append(Action(t, kind, duration))
        if len(window) >= 4 and all(abs(step[4]) >= .04 for step in window[2:]):
            growth = [step[4] for step in window[2:]]
            label = "GROW" if min(growth) > 0 else "SHRINK" if max(growth) < 0 else None
            if label and not any(a.kind == label and t-a.t < 2 for a in result[-4:]):
                result.append(Action(t, label, 1.))
    return result


def align(left, right, lag):
    """Ordered matching tolerates missed actions and unequal displayed duration."""
    display = {"TURN": "CHANGE", "REVERSAL": "CHANGE", "GROW": "SCALE", "SHRINK": "SCALE"}
    right = list(right)
    matches = []
    cursor = 0
    for a in left:
        for index in range(cursor, len(right)):
            b = right[index]
            error = b.t-a.t-lag
            if error > 1:
                break
            if abs(error) > 1 or display.get(a.kind,a.kind) != display.get(b.kind,b.kind):
                continue
            if max(a.duration,b.duration) > 2*min(a.duration,b.duration)+.5:
                continue
            matches.append((a,b,abs(error)))
            cursor = index+1
            break
    return matches


def match(left, right, left_relative, right_relative, settings):
    """Use one feasible display lag for all matched behavior and peer observations."""
    options = []
    for lag in np.arange(-settings["overlap_lag_s"], settings["overlap_lag_s"]+.1,.5):
        paired = align(left,right,lag)
        kinds = {a.kind for a,_,_ in paired}
        independent = {(a.t,b.t) for a,b,_ in paired}
        transitions = {"TURN","REVERSAL"} & kinds or {"STOP","RESUME"} <= kinds
        if not (len(independent)>=settings["support_minimum_actions"] and
                len(kinds)>=settings["support_minimum_action_types"] and transitions):
            continue
        span = paired[-1][0].t-paired[0][0].t
        if span < 1.:
            continue
        peers = peer_match(left_relative, right_relative, lag)
        score = 2*len(paired)/(len(left)+len(right)) - .12*mean(e for _,_,e in paired)
        options.append({"score":score,"lag":float(lag),"pairs":[(a.kind,b.kind,a.t,b.t) for a,b,_ in paired],
                        "peers":peers,"last_support":max(max(a.t,b.t) for a,b,_ in paired)})
    return max(options,key=lambda row: (row["score"],row["peers"]),default=None)


def peer_match(left, right, lag):
    """Match ordered observations from the same local peer on each side."""
    best = 0
    for a in left.values():
        for b in right.values():
            paired = align(a,b,lag)
            kinds = {x.kind for x,_,_ in paired}
            if len(kinds) >= 2:
                best = max(best, len(paired))
    return best


def pair_support(left, right, context, active, window):
    """Derive only camera-local ordering, proximity changes and occlusion cues."""
    output = []
    prior = None
    for t in sorted(set(left) & set(right)):
        if t < window or t > active:
            continue
        a, b = left[t], right[t]
        v = context.get(t)
        relative = b["center"]-a["center"]
        distance = float(np.linalg.norm(relative))/max(a["width"],b["width"])
        if distance > 5:
            prior = None
            continue
        overlap = ((np.minimum(a["box"][2:],b["box"][2:]) -
                    np.maximum(a["box"][:2],b["box"][:2])).clip(0).prod())
        occlusion = overlap / min(a["area"],b["area"]) >= .23
        lead = None
        if v is not None and v[1] > .16:
            along = float(v[0] @ relative)/(np.linalg.norm(v[0])+1e-8)/a["width"]
            lead = "PEER_AHEAD" if along>.6 else "PEER_BEHIND" if along<-.6 else None
        if prior is not None and t-prior[0] <= .51:
            _, old_dist, old_lead, old_occlusion = prior
            if distance < old_dist-.30:
                output.append(Action(t,"CLOSING",.5))
            elif distance > old_dist+.30:
                output.append(Action(t,"SEPARATING",.5))
            if lead and old_lead and lead != old_lead:
                output.append(Action(t, "ORDER_SWAP", .5))
            if occlusion != old_occlusion:
                output.append(Action(t,"OVERLAP_BEGIN" if occlusion else "OVERLAP_END",.5))
        if lead and (prior is None or lead != prior[2]):
            output.append(Action(t,lead,.5))
        prior = t,distance,lead,occlusion
    return [next(events) for _,events in groupby(output,key=lambda action: action.kind)]


def mutual(options, margin):
    """Deterministic mutual winners with explicit abstention under competition."""
    ranked = defaultdict(list)
    for pair, score in options.items():
        for key in pair:
            ranked[key].append((score,pair))
    selected = set()
    contested = set()
    for key, rows in ranked.items():
        rows.sort(reverse=True)
        if len(rows)>1 and rows[0][0]-rows[1][0]<margin:
            contested.update(pair for _,pair in rows)
        else:
            selected.add((key,rows[0][1]))
    winners = {pair for pair in options if all((k,pair) in selected for k in pair)}
    return winners, contested


class Hypotheses:
    """Maintain alternatives until their support changes or their window expires."""
    def __init__(self, settings):
        self.settings = settings
        self.pending = {}
        self.accepted = {}
        self.owners = set()
        self.unknown = set()
        self.log = []

    def step(self, t, evidence):
        fresh = {pair: row for pair,row in evidence.items() if not self.owners.intersection(pair)}
        for pair in sorted(self.pending.keys()-fresh.keys()):
            self.unknown.add(pair)
            self.log.append((t,pair,"UNKNOWN"))
        self.pending = {pair: self.pending.get(pair,(t,row["last_support"])) for pair,row in fresh.items()}
        winners, contested = mutual({pair:r["score"] for pair,r in fresh.items()},
                                    self.settings["competitor_margin"])
        self.unknown.update(contested)
        for pair in sorted(winners):
            first, old_support = self.pending[pair]
            row = fresh[pair]
            if (self.owners.intersection(pair) or t-first < self.settings["confirmation_delay_s"]
                    or row["last_support"] <= old_support):
                continue
            self.accepted[pair] = t
            self.owners.update(pair)
            self.log.append((t,pair,"RESEARCH_LINK"))
        return contested
