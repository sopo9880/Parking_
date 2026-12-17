"""A second count path: independently rebuild complete components and audit every bundle."""
from collections import Counter, defaultdict
from itertools import combinations

from ce_io import (np, HOME, BOXES, PA, check, load, stage,
                   digest, pin, write_stage)
import ce_score as primary


def group(active, edges):
    """Union-find, not the fitting-time graph traversal."""
    root = {v:v for v in active}

    def find(v):
        while root[v]!=v:
            root[v] = root[root[v]]
            v = root[v]
        return v

    for a,b in edges:
        if a[0] == b[0]:
            raise ValueError("Same-view edge")
        if a in root and b in root:
            root[find(a)] = find(b)
    classes = defaultdict(list)
    for v in root:
        classes[find(v)].append(v)
    for vertices in classes.values():
        if len({v[0] for v in vertices}) != len(vertices):
            raise ValueError("Conflicting camera")
        if not set(combinations(sorted(vertices),2)) <= edges:
            raise ValueError("Transitive chain without evidence")
    return list(classes.values())


def audit_counts(clusters, active, mapper, target):
    """Count identities by distinct mapped (component, code), including unknown-only components."""
    emitted = {(c,i):mapper[c][i] for c,i in active if i in mapper[c]}
    seen = set(emitted.values())
    membership = {(n,emitted[x]) for n,vals in enumerate(clusters) for x in vals if x in emitted}
    known = len({n for n,k in membership})
    pred = len(clusters)
    good = len(emitted)-len(membership)
    bad = len(membership)-known
    other = len(active)-len(emitted)+known-pred
    unresolved = len(membership)-len(seen)
    missed = len(target-seen)
    free = len(seen-target)
    located = not (free or missed or unresolved or bad)
    assert pred == len(active)-good-bad-other
    assert pred-len(target) == pred-known+unresolved+free-missed-bad
    return dict(total=pred,truth=len(target),unknown_only=pred-known,known_count=known,
                missed_occupied=missed,seen_on_free=free,remaining_duplicates=unresolved,
                correct_collapse=good,collapsed_different=bad,unlocated_raw=len(active)-len(emitted),
                unverified_collapse=other,exact_locations=int(located),
                wrong_at_exact=int(pred==len(target) and not located),abs_error=abs(pred-len(target)),
                mapped_error=abs(known-len(target)),exact=int(pred==len(target)),
                joint=int(pred==len(target) and located),under=int(pred<len(target)),over=int(pred>len(target)))


def field_check():
    import ce_field as site
    report = stage("site-final",primary.config("site"))
    fit = stage("field",site.config())
    old = load(check(PA / "temporal/site.json",BOXES))
    held = stage("hold",dict(fit=digest("field"),**site.config()))
    assert len(held["boxes"]) == len(old) == 498
    n = Counter()
    for row,r in zip(old,held["boxes"],strict=True):
        q = np.asarray(row["arms"]["R"]).reshape(-1,6)
        assert (row["key"],row["index"],len(q)) == (r["key"],r["index"],r["count"])
        assert np.allclose(q[:,:4],np.array(r["boxes"]).reshape(-1,4))
        assert np.allclose(q[:,:2]+q[:,2:4],np.array(r["centers"]).reshape(-1,2)*2)
        if row["main"] and row["grid"] >= 600:
            n[row["grid"],row["index"]] = len(q)
    assert len(n)==282 and sum(n.values())==report["centers"]
    y = load(check(HOME/"ParkingDetectorQuality/field-counts-private.json",
                   "1f58ece03307cb39b58b3a7e855dbc93b031fc240bf14635210cf14a0278d7e1"))["truth"]
    errors = [[abs(n[20*t,c]-y[t][c]) for c in range(3)] for t in range(30,124)]
    assert sum(map(sum,errors))==report["abs_error"] and sum(not any(r) for r in errors)==report["exact"]
    assert report["forms"] == primary.review()
    assert not held["deductions"]
    for p, by in fit.items():
        for f,z in by.items():
            new = report["field"][p]["rates"][f]
            assert new["n"]==(4*int(f)+1)*(8*6)**2
            assert new["locked"] == len(z["links"])
    return dict(verified_boxes=sum(len(r["arms"]["R"]) for r in old),panel_estimates=len(n))


def audit():
    import ce_diag as diag
    ce,data,_,pos,frames,labels,mapping,_ = primary.observations()
    report = stage("public-score",primary.config("public"))
    stage("diagnostic",diag.config())
    aux = stage("diagnostic-score",dict(parent=digest("diagnostic"),config=diag.config()))
    site = field_check()
    totals, summaries = defaultdict(Counter), defaultdict(lambda:defaultdict(Counter))
    checks = 0
    rates = defaultdict(set)
    cf = Counter()
    changes = defaultdict(Counter)
    forms = defaultdict(Counter)
    for obs,est in zip(frames["table"],data["estimates"],strict=True):
        key = "-".join(map(str, obs["cameras"]))
        codes = [(c, obs["day"], t) for c,t in zip(obs["cameras"],obs["minutes"],strict=True)]
        active = set(map(tuple,obs["active"]))
        valid = all(k in labels for k in codes)
        if valid:
            target = {k for stamp in codes for k,v in labels[stamp].items() if v}
            consistent = all(labels[x][i]==labels[y][i] for x,y in combinations(codes,2)
                             for i in set(labels[x]) & set(labels[y]))
            tags = ["same_minute" if obs["span"]==0 else "lagged", "agree" if consistent else "conflict",
                    "day"+str(pos["test_days"].index(obs["day"])+1)]
            if "same_minute" in tags and consistent:
                tags.append("clean")
        for m in ce.METHODS:
            es = {(tuple(a),tuple(b)) for a,b in data["models"][key][m]}
            rates[m].update(es)
            sets = group(active,es)
            assert len(sets)==est[m]
            checks += 1
            if not valid:
                continue
            r = audit_counts(sets,active,mapping,target)
            if m=="T":
                old = r
            d1,d2 = r["abs_error"]-old["abs_error"],r["mapped_error"]-old["mapped_error"]
            r.update(better=int(d1<0),worse=int(d1>0),mapped_better=int(d2<0),mapped_worse=int(d2>0),
                     more_correct_but_worse=int(d2>0 and r["correct_collapse"]>old["correct_collapse"]))
            totals[m].update(r)
            for tag in tags:
                summaries[m][tag].update(r)
            if m in ("T","X"):
                forms[m].update(strict_joint=int(r["joint"] and r["unverified_collapse"]==0),
                                with_unknown=int(r["joint"] and r["unverified_collapse"]>0))
            if m=="X":
                # Post-outcome accounting only. A label-conditioned counterfactual is not an estimator.
                delta = [r[k]-old[k] for k in ("correct_collapse","collapsed_different","unverified_collapse")]
                good,bad,unknown = delta
                assert min(delta)>=0 and sum(delta)==old["total"]-r["total"]
                oracle = old["total"]-good
                cf.update(removed=sum(delta),known=good,wrong=bad,unknown=unknown,
                          only_known_ae=abs(oracle-r["truth"]),only_known_exact=int(oracle==r["truth"]),
                          improved_through_unverified=int(d1<0 and good==0 and unknown>0 and not bad),
                          improved_through_bad=int(d1<0 and good==0 and bad>0 and not unknown))
                if r["joint"]>old["joint"]:
                    changes["new"].update(n=1,any_unknown=int(unknown>0),only_unknown=int(unknown>0 and good==0),
                                          only_known=int(good>0 and not unknown),any_wrong=int(bad>0),
                                          any_known=int(good>0),earliest=int("day1" in tags),
                                          same_minute=int("same_minute" in tags))
    for key,m in report["methods"].items():
        assert all(m["all"][k]==v for k,v in totals[key].items())
        for name, counts in summaries[key].items():
            assert all(m["strata"][name][k]==v for k,v in counts.items())
        got = Counter()
        for (a,i),(b,j) in rates[key]-rates["T"]:
            res = "unknown" if i not in mapping[a] or j not in mapping[b] else (
                "same" if mapping[a][i]==mapping[b][j] else "different")
            got[res] += 1
        assert all(m["additional"][k]==got[k] for k in ("same","different","unknown"))
    assert checks == 4572*6
    assert changes["new"]["n"] == report["patterns"]["gain_joint"]
    assert cf["known"]+cf["wrong"]+cf["unknown"]==cf["removed"]
    for name in ("12","13","23"):
        assert aux[name]["decision"]["candidate"] is False
    out = dict(counts_checked=checks,scored=6*report["methods"]["X"]["all"]["n"],
               counterfactual=dict(cf),new_joint=changes["new"],strict_joint=dict(forms),**site)
    cfg = dict(inputs={s:digest(s) for s in ("public-score","site-final","diagnostic-score")},
               code=pin(["ce_audit.py"]))
    write_stage("audit",cfg,out)
    print(out)


if __name__ == "__main__":
    audit()
