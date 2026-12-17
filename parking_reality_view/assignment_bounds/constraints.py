"""A partial partition of three anonymous views. No vehicle IDs or learned parameters."""
from itertools import combinations

METHODS = "ACDEVP"
BANDS = ("raw", "W", "lock", "Q")


def clusters(edges):
    """Yield connected components, without closing an unsupported two-edge chain."""
    graph = {}
    for a, i, b, j in edges:
        if a >= b:
            raise ValueError("Expected distinct cameras in increasing order")
        graph.setdefault((a, i), set()).add((b, j))
        graph.setdefault((b, j), set()).add((a, i))
    seen = set()
    for seed in graph:
        if seed in seen:
            continue
        nodes, stack = set(), [seed]
        while stack:
            node = stack.pop()
            if node not in nodes:
                nodes.add(node)
                stack.extend(graph[node] - nodes)
        seen |= nodes
        ok = (len(set(c for c, _ in nodes)) == len(nodes)
              and all(len(graph[v]) == len(nodes)-1 for v in nodes))
        yield sorted(nodes), ok


def pair_set(groups):
    return {u + v for g in groups for u, v in combinations(sorted(g), 2)}


def close(edges, fixed=()):
    """Accept only direct cliques; preserve *accepted* old groups on conflicts."""
    fixed_edges = pair_set(fixed)
    groups = []
    for group, ok in clusters(set(edges) | fixed_edges):
        if ok:
            groups.append(group)
        else:
            groups.extend(g for g in fixed if g[0] in group)
    return sorted(groups)


def interval(streams, fixed=(), motion=True):
    """Sharp cardinality range, or None if a required group is inconsistent.

    streams maps exactly three cameras to strings of 'S', 'M', '?'.
    fixed contains disjoint pairs or triples with one observation per camera.
    Each observation is assumed to be one visible vehicle, injective per camera.
    Nothing here asserts those assumptions in a real deployment.
    """
    if len(streams) != 3 or any(set(v) - set("SM?") for v in streams.values()):
        raise ValueError("Expected three anonymous S/M/? streams")
    taken = set()
    # Fixed pairs may each receive one observation from the absent view.
    holes = {c: [] for c in streams}
    conflict = False
    for group in fixed:
        cams = {c for c, _ in group}
        if not (2 <= len(group) == len(cams) <= 3 and cams <= streams.keys()):
            raise ValueError("Invalid fixed group")
        states = set()
        for c, i in group:
            if (c, i) in taken or not 0 <= i < len(streams[c]):
                raise ValueError("Repeated or unavailable observation")
            taken.add((c, i))
            if motion and streams[c][i] != "?":
                states.add(streams[c][i])
        if len(states) > 1:
            conflict = True
        for c in streams.keys() - cams:
            holes[c].append(next(iter(states), "?"))
    if conflict:
        return None
    s = m = u = total = 0
    for c, raw in streams.items():
        free = [k for i, k in enumerate(raw) if (c, i) not in taken]
        total += len(free)
        h = holes[c]
        u = max(u, len(free) - len(h))
        if motion:
            s = max(s, free.count("S") - h.count("S") - h.count("?"))
            m = max(m, free.count("M") - h.count("M") - h.count("?"))
    return [len(fixed) + max(s + m, u), len(fixed) + total]


def predict(streams, candidates=None):
    """Edges are local to these three cameras; never consult a fourth view."""
    n = sum(map(len, streams.values()))
    raw = [max(map(len, streams.values())), n]
    w = interval(streams)
    if candidates is None:
        return dict(raw=raw, W=w)
    groups = {"A": []}
    for tag in "CDEV":
        groups[tag] = close(candidates[tag])
    groups["P"] = close(candidates["V"], groups["D"])
    assert pair_set(groups["D"]) <= pair_set(groups["P"])
    lock = interval(streams, groups["P"], False)
    q = interval(streams, groups["P"])
    counts = {k: n - sum(len(g)-1 for g in v) for k, v in groups.items()}
    assert lock[1] == counts["P"] <= counts["D"]
    assert q is None or max(w[0], lock[0]) <= q[0] <= q[1] == lock[1]
    return dict(raw=raw, W=w, lock=lock, Q=q, groups=groups, counts=counts)
