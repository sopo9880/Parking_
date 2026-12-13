"""Evidence from other views may select a local observation, never generate a vehicle.

An observation (view, position index) has no vehicle ID. All input coordinates
are normalized xyxy. Edges refer to automatically learned recurring positions.
"""
from collections import Counter, defaultdict
from itertools import combinations
import numpy as np
from record import HERE
from parking_infer import box_iou, observe
from parking_groups import snapshot

POLICIES = ('A','B','C','D','E','Cpast','Dpast','Dsame')


def xy(boxes):
    if not len(boxes):
        return np.empty((0,4), float)
    arr = np.asarray(boxes, dtype=float)
    if arr.ndim != 2 or arr.shape[1] not in (4,6):
        raise ValueError('Normalized boxes only')
    arr = arr[:, :4]
    if not np.isfinite(arr).all() or (arr < 0).any() or (arr > 1).any() or (arr[:,2:] <= arr[:,:2]).any():
        raise ValueError('Invalid box')
    return arr


def compare_local(positions, main, auxiliary):
    """Assign main unchanged. Inspect all competitors before suppressing duplicates."""
    pos, src, alt = map(xy, (positions, main, auxiliary))
    assigned = observe(src, pos)
    occupied = {i for i, _ in assigned}
    shadow = box_iou(alt[:,None], src[None,:]) >= .5
    similar = box_iou(alt[:,None], alt[None,:]) >= .5
    np.fill_diagonal(similar,False)
    eligible = box_iou(alt[:,None], pos[None,:]) >= .5
    per_place = eligible.sum(0)
    proposed, why = [], Counter()
    for j, ok in enumerate(eligible):
        ids = np.flatnonzero(ok)
        if shadow[j].any():
            why['primary_overlap'] += 1
        elif similar[j].any():
            why['auxiliary_overlap'] += 1
        elif not len(ids):
            why['no_location'] += 1
        elif len(ids)>1 or per_place[ids[0]]>1:
            why['ambiguous'] += 1
        elif ids[0] in occupied:
            why['already_shown'] += 1
        else:
            proposed.append([int(ids[0]),j])
            why['proposed'] += 1
    assert sum(why.values()) == len(alt)
    return dict(direct=assigned, more=proposed, audit=dict(why))


def adjacency(views, links):
    """A cluster has at most one member per view and all direct links."""
    graph = defaultdict(set)
    for a,b in links:
        p,q = tuple(a),tuple(b)
        if p[0] not in views or q[0] not in views or p[0]==q[0] or q in graph[p]:
            raise ValueError('Invalid or repeated pair')
        graph[p].add(q)
        graph[q].add(p)
    for p,neighbors in graph.items():
        component = neighbors | {p}
        if (len(component)!=len({v for v,i in component}) or
            any(graph[q]|{q} != component for q in neighbors)):
            raise ValueError('Never infer links transitively')
    return dict(graph)


def nodes(view_status, column):
    return {(c,p) for c, frame in view_status.items() for p,_ in frame[column]}


def decide(view_status, graph, minutes, frequency):
    """Decision time is the last capture. 'past' is a separate directional control."""
    if set(view_status)!=set(minutes) or len(view_status)!=3:
        raise ValueError('Need all three local observations')
    if any(type(t)!=int or not 0<=t<1440 for t in minutes.values()):
        raise ValueError('Expected minutes of the same day')
    if max(minutes.values())-min(minutes.values())>5:
        raise ValueError('Frame bundle too far apart')
    direct = nodes(view_status, 'direct')
    proposed = nodes(view_status, 'more')
    if direct & proposed:
        raise ValueError('Do not overwrite a primary observation')
    picked = {m:set() for m in POLICIES}
    picked['B'] = proposed
    for x in proposed:
        for y in graph.get(x, ()):
            if y not in direct and y not in proposed:
                continue
            if y[0]==x[0]:
                raise ValueError('Same-camera confirmation')
            lag = minutes[y[0]]-minutes[x[0]]
            picked['D'].add(x)
            if lag<=0:
                picked['Dpast'].add(x)
            if lag==0:
                picked['Dsame'].add(x)
            if y in direct:
                picked['C'].add(x)
                if lag<=0:
                    picked['Cpast'].add(x)
    # A selection-budget control. Uses the same K but not the recommended positions.
    for cam in view_status:
        limit = sum(c==cam for c,i in picked['D'])
        ranked = sorted((x for x in proposed if x[0]==cam),key=lambda x:(-frequency[x],x[1]))
        picked['E'].update(ranked[:limit])
    assert len(picked['D']) == len(picked['E'])
    assert picked['Cpast']<=picked['C']<=picked['D']<=proposed
    assert picked['Dsame']<=picked['Dpast']<=picked['D']
    return picked


def active_groups(active, graph):
    """Keep the earlier count definition and reject a malformed graph."""
    edges = [(p,q) for p in sorted(active) for q in sorted(graph.get(p,())) if p<q and q in active]
    return snapshot(active,edges)


def observe_three(positions, links, main, auxiliary, minutes, training_hits):
    """Online interface for one complete triplet, after initialization on earlier days."""
    cameras = set(positions)
    if len(cameras)!=3 or any(set(z)!=cameras for z in [main,auxiliary,minutes,training_hits]):
        raise ValueError('Missing views are not empty parking lots')
    g = adjacency(cameras,links)
    hits = {}
    for cam in cameras:
        if len(positions[cam])!=len(training_hits[cam]):
            raise ValueError('Invalid training counts')
        hits.update({(cam,i):n for i,n in enumerate(training_hits[cam])})
    if not g.keys()<=hits.keys():
        raise ValueError('Location missing from source')
    frames = {c:compare_local(positions[c],main[c],auxiliary[c]) for c in cameras}
    selected = decide(frames,g,minutes,hits)
    primary = nodes(frames,'direct')
    controls = {m:active_groups(primary|selected[m],g)['count'] for m in POLICIES}
    assert controls['A']==controls['C']==controls['Cpast']
    return dict(latest_minute=max(minutes.values()), frames=frames,
        supplemental={m:sorted(pts) for m,pts in selected.items()}, group_counts=controls,
        identity=None,unique_cars=None,facility_total=None)
