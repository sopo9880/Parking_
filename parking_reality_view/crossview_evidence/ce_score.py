"""CE01 reference readers. Run site and public in *separate* Python processes post-seal."""
from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean

from ce_io import (sys, np, ROOT, PA, OP, VIEWS, load, sha, check, pin, stage,
                   digest, write_stage)

INSTANCE = "268ab3ec166b1bc9c31573890b6c90d14e2f67595298db9142659a677f5d121b"


def config(name):
    sources = ["public"] if name == "public" else ["field", "hold"]
    return dict(inputs={k: digest(k) for k in sources},
                code=pin(["DIAGNOSTIC_ko.md", "ce_score.py"]))


def review():
    meta = []
    for filename in ("first", "second"):
        path = OP / "review"
        r = load(path / (filename+".json"))
        wanted = {(s, p) for s in range(1, 25) for p in range(1, 4)}
        assert len(r) == 72 and {(v["sample"],v["panel"]) for v in r} == wanted
        stamp = sha(path / "private-sample.json")
        submissions = PA / "blind" / stamp / filename
        done = sum((submissions/f"{s:02d}-{p}.json").is_file() for s, p in wanted)
        meta.append(dict(n=len(r), completed=sum(row["view_complete"] is True for row in r),
                         blanks=sum(all(v is None for k,v in row.items() if k not in {"sample", "panel"})
                                    for row in r), submitted=done))
    return meta


def site():
    import ce_field as ce
    chosen = stage("field", ce.config())
    hold = stage("hold", dict(fit=digest("field"), **ce.config()))
    diag = {}
    for name, orig in chosen.items():
        d = hold["choices"][name]
        stats = {}
        for freq, r in orig.items():
            scores = r["family"]
            q = max(scores, key=lambda x:x["peak"])
            seq = d["scores"][freq]
            stats[freq] = dict(peak=q["peak"], peak_lag_s=q["lag"]/int(freq),
                               best_lag_s=r["lag"]/int(freq) if r["lag"] is not None else None,
                               held=sum(x["ok"] for x in seq), locked=len(r["links"]),
                               **{k:sum(s[k] for s in scores) for k in ("n","above","repeated","unique")})
        diag[name] = dict(rates=stats, decision=d["decision"])
    sys.path.insert(0, str(ROOT / "evidence_bridge"))
    from score_series import references
    y, refs, camera, tests = references()
    from points import assignments
    rows = sorted((r for r in hold["boxes"] if r["main"]), key=lambda r:(r["grid"], r["index"]))
    assert [(r["grid"], r["index"]) for r in rows] == [(20*i,k) for i in range(124) for k in range(3)]
    x = np.array([r["count"] for r in rows]).reshape(124, 3)
    assert y.shape == x.shape
    a, b = x[30:], y[30:]
    delta = a-b
    cols = []
    for i, e in enumerate(delta.T):
        cols.append(dict(n=len(e), abs_error=abs(e).sum(), equal=(e==0).sum(), low=(e<0).sum(),
                         high=(e>0).sum(), signed=e.sum(), range=[a[:,i].min(),a[:,i].max()],
                         avg=a[:,i].mean()))
    points = Counter()
    selected = set()
    for r in hold["boxes"]:
        j = r["index"]
        assert r["count"] == len(r["boxes"]) == len(r["centers"])
        for p, pts, label in tests.get(r["key"],[]):
            if camera[p] != j:
                continue
            assert pts == round(r["tick"],6)
            selected.add(r["key"])
            if label != "OCCUPIED":
                continue
            points["n"] += 1
            norm = np.array(r["boxes"]).reshape(-1,4)/[864,486,864,486]
            for rad in (12,20,30):
                result,_ = assignments(norm,refs[str(j+1)]["points"],"bottom"+str(rad))
                points[str(rad)] += int(p in result)
    assert points["n"] == 45 and len(selected) == 42
    assert abs(delta).sum() == 172 and points["20"] == 39
    summary = dict(panels=cols, n=len(a), exact=(delta==0).all(axis=1).sum(),
                   centers=a.sum(), abs_error=abs(delta).sum(), points=points,
                   deductions=hold["deductions"], forms=review(), field=diag, controls=ce.controls())
    write_stage("site-final", config("site"), summary)
    print(cols, points, summary["forms"])


def category(e, mapping):
    (a, i), (b, j) = e
    l, r = mapping[a].get(i), mapping[b].get(j)
    if l is None or r is None:
        return "unknown"
    return "same" if l == r else "different"


def describe(links, mapping):
    counter = Counter(same=0, different=0, unknown=0)
    counter.update(category(e,mapping) for e in links)
    return dict(n=len(links), **counter)


def vehicle_box_check(original, pos, images):
    """One assignment over all admitted boxes per photo, before selecting any edge."""
    from instance_audit import allowed, annotated
    from align import one_to_one
    from parking_infer import box_iou
    archive = ROOT / "reports/clock-geometry/metrics/instance.json"
    old = load(check(archive, INSTANCE))
    detections = {(r["cam"],r["day"],r["minute"]):np.asarray(r["boxes"]).reshape(-1,6)[:,:4]
                  for r in original}
    flags = {}
    counter = Counter()
    for c in VIEWS:
        truth, h = annotated(images.parent, c)
        assert old["hashes"][str(c)] == h
        for row in pos["cameras"][str(c)]["frames"]:
            key = (c, row["day"], row["minute"])
            if key[1] not in pos["test_days"]:
                continue
            if key not in truth:
                counter["missing"] += 1
                continue
            rect, boxes = truth[key]
            gt = boxes[allowed(boxes,rect,"center")]
            pred = detections[key]
            good = np.flatnonzero(allowed(pred,rect,"center"))
            sims = box_iou(pred[good,None],gt[None])
            matched,_ = one_to_one((sims>=.5)*(sims+min(sims.shape)+1))
            hits = set(good[matched])
            flags[key] = {i:int(j in hits) for i,j in row["hits"] if j in good}
            counter.update(tested=1, detections=len(good), truth=len(gt), hits=len(hits))
    assert counter == dict(missing=13, tested=1407, detections=33368, truth=35999, hits=32015)
    return flags, counter


def distinct_pairs(stamps, mapping, flags):
    breakdown = defaultdict(lambda: Counter(n=0, missing=0, both=0, one=0, neither=0))
    for edge, day, t, u in sorted(stamps):
        (a,i),(b,j) = edge
        kind = category(edge, mapping)
        x, y = flags.get((a,day,t),{}).get(i), flags.get((b,day,u),{}).get(j)
        state = "missing" if x is None or y is None else ("neither","one","both")[x+y]
        for k in ("all", "same_minute" if t==u else "lagged", kind,
                  kind+("_same_minute" if t==u else "_lagged")):
            breakdown[k]["n"] += 1
            breakdown[k][state] += 1
    return dict(breakdown)


def observations():
    import ce_public as ce
    data = stage("public", ce.config())
    original, pos, frames, _ = ce.load_inputs()
    sys.path.insert(0, str(ROOT / "clock_geometry"))
    from parking_refs import load as truth, match
    patches, labels = truth()
    pairs = {v:match(pos["cameras"][str(v)]["centers"],patches[v]) for v in VIEWS}
    mapping, strict = ({v:r[k] for v,r in pairs.items()} for k in (0,1))
    assert sum(map(len,mapping.values())) == 313
    return ce, data, original, pos, frames, labels, mapping, strict


def classify(refs, row, n):
    conflict = any(l[k]!=r[k] for l,r in combinations(refs,2) for k in l.keys() & r.keys())
    classes = ["all", "same_minute" if row["span"]==0 else "lagged",
               "conflict" if conflict else "agree", "day"+str(n)]
    if not conflict and row["span"]==0:
        classes.append("clean")
    return classes


def overview(r):
    a = Counter()
    for v in r:
        a.update(v)
    return dict(n=len(r), **a, mae=a["abs_error"]/len(r), mapped_mae=a["mapped_error"]/len(r))


def macro(series, anchor):
    pairs = [(overview(vals), overview(anchor[k])) for k, vals in series.items()]
    return dict(n=len(pairs), mean_mae=mean(a["mae"] for a,b in pairs),
                lower=sum(a["abs_error"]<b["abs_error"] for a,b in pairs),
                higher=sum(a["abs_error"]>b["abs_error"] for a,b in pairs),
                fewer_duplicated=sum(a["remaining_duplicates"]<b["remaining_duplicates"] for a,b in pairs),
                more_joint=sum(a["joint"]>b["joint"] for a,b in pairs),
                fewer_joint=sum(a["joint"]<b["joint"] for a,b in pairs))


def gates(result):
    t, x, n = (result[k] for k in ("T","X","N"))
    a, b = t["all"], x["all"]
    checks = dict(more_same=x["links"]["same"] > t["links"]["same"],
                  beat_placebo=x["additional"]["same"] > n["additional"]["same"],
                  no_new_wrong=x["links"]["different"] <= t["links"]["different"],
                  no_new_bad_debit=b["collapsed_different"] <= a["collapsed_different"],
                  no_new_unverified=b["unverified_collapse"] <= a["unverified_collapse"],
                  fewer_duplicates=b["remaining_duplicates"] < a["remaining_duplicates"],
                  lower_mae=b["abs_error"] < a["abs_error"], more_joint=b["joint"] > a["joint"])
    return dict(checks=checks, passed=all(checks.values()))


def public():
    ce, data, original, pos, frames, labels, mapping, strict = observations()
    from decomposition import split
    g = {k:{m:ce.edges(es) for m,es in graphs.items()} for k,graphs in data["models"].items()}
    unions = {m:set.union(*(graphs[m] for graphs in g.values())) for m in ce.METHODS}
    stats, by_camera = [{k:defaultdict(list) for k in ce.METHODS} for _ in range(2)]
    seen, new_events = set(), set()
    active_edges = defaultdict(set)
    patterns = Counter()
    for row, estimates in zip(frames["table"], data["estimates"], strict=True):
        cams, day, minutes = row["cameras"], row["day"], row["minutes"]
        keys = [(c,day,t) for c,t in zip(cams, minutes, strict=True)]
        assert row["span"] == max(minutes)-min(minutes) <= 5
        if not all(k in labels for k in keys):
            continue
        seen.update(keys)
        key = "-".join(map(str,cams))
        refs = [labels[k] for k in keys]
        tags = classify(refs, row, pos["test_days"].index(day)+1)
        active = set(map(tuple,row["active"]))
        times = dict(zip(cams,minutes,strict=True))
        for m in ce.METHODS:
            assert g[key]["T"] <= g[key][m]
            links = {(l,r) for l,r in g[key][m] if l in active and r in active}
            active_edges[m] |= links
            if m == "X":
                for e in links-g[key]["T"]:
                    new_events.add((e, day, times[e[0][0]], times[e[1][0]]))
            record = dict(active=sorted(active), local=len(active), graph=dict(edges=links,count=estimates[m]))
            v = split(record, refs, mapping, "graph")
            e = v["total"]-v["truth"]
            v.update(abs_error=abs(e), mapped_error=abs(v["known_count"]-v["truth"]),
                     exact=int(e==0), joint=int(e==0 and v["exact_locations"]),
                     under=int(e<0), over=int(e>0))
            if m == "T":
                ref = v
            v.update(better=int(v["abs_error"]<ref["abs_error"]), worse=int(v["abs_error"]>ref["abs_error"]),
                     mapped_better=int(v["mapped_error"]<ref["mapped_error"]),
                     mapped_worse=int(v["mapped_error"]>ref["mapped_error"]),
                     more_correct_but_worse=int(v["correct_collapse"]>ref["correct_collapse"] and
                                                v["mapped_error"]>ref["mapped_error"]))
            for tag in tags:
                stats[m][tag].append(v)
            by_camera[m][key].append(v)
            if m=="X":
                patterns["gain_joint"] += int(v["joint"]>ref["joint"])
                patterns["lose_joint"] += int(v["joint"]<ref["joint"])
                patterns["reduced"] += int(v["total"]<ref["total"])
    summary = {}
    for m in ce.METHODS:
        add = unions[m]-unions["T"]
        ss = {k:overview(v) for k,v in sorted(stats[m].items())}
        summary[m] = dict(links=describe(unions[m], mapping), additional=describe(add,mapping),
                          strict_new=describe(add,strict), active_new=describe(add&active_edges[m],mapping),
                          all=ss.pop("all"), strata=ss, macro=macro(by_camera[m],by_camera["T"]))
    t = summary["T"]
    assert t["links"] == dict(n=181, same=128, different=0, unknown=53)
    assert (t["all"]["n"], t["all"]["joint"], t["all"]["remaining_duplicates"]) == (4571,18,10286)
    assert t["macro"]["n"] == 81
    flags, checks = vehicle_box_check(original, pos, ce.IMAGES)
    event_stats = distinct_pairs(new_events, mapping, flags)
    totals = {m:sum(len(r[m]) for r in data["proposals"].values()) for m in ("X","N","O","L")}
    # An unavailable first half short-circuits the pair; never pad it with synthetic zeroes.
    sizes = np.array([r["n"] for r in data["audit"].values() if len(r["n"])==2 and min(r["n"])>=25])
    report = dict(methods=summary, patterns=patterns, gates=gates(summary), boxes=checks, events=event_stats,
                  unique_images=len(seen), all_bundles=len(frames["table"]), proposals=totals,
                  eligible=len(sizes), skipped=len(data["audit"])-len(sizes),
                  transition_range=[sizes.min(axis=0),sizes.max(axis=0)], strict=sum(map(len,strict.values())))
    write_stage("public-score", config("public"), report)
    for m, s in summary.items():
        v = s["all"]
        print(m,s["additional"],[v[k] for k in ("mae","mapped_mae","joint","collapsed_different",
                                                "unverified_collapse","remaining_duplicates")])
    print(report["gates"], report["events"].get("unknown"))


if __name__ == "__main__":
    {"site":site, "public":public}[sys.argv[1]]()
