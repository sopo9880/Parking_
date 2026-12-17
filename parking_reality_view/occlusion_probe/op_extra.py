"""Predeclared transfer and duplicate sensitivity. No new inferences."""
from collections import defaultdict, Counter
from op_replay import sealed
from op_inputs import DOMAINS, OUT, read, save
from op_core import np, boxes, match, iou, compose, project, decision, regions, ARMS
from op_public import summarize, filter_roi


def fresh_labels(rows):
    import pklot
    refs = {}
    for source in pklot.PK_SOURCES:
        ids = {int(r["key"]) for r in rows if r["source"] == source}
        assert len(ids) == 48
        truth = pklot.subset_targets(source, ids)
        for r in pklot.metadata(source):
            if r["id"] not in ids:
                continue
            l,t,w,h = r["annotationsRectangle"]
            rect = np.array([l,t,l+w,t+h])
            gt = np.array(truth[r["id"]],float).reshape(-1,4)
            refs[source,str(r["id"])] = (filter_roi(gt,rect),rect)
    return refs


def sequence(rows, refs):
    observations = defaultdict(list)
    for r in rows:
        gt,rect = refs[r["source"],r["key"]]
        obs = {a:len(filter_roi(b,rect)) for a,b in compose(r).items()}
        observations[r["source"],r["block"]].append((r["index"],len(gt),obs))
    out = defaultdict(Counter)
    for group in observations.values():
        assert [z[0] for z in group] == list(range(4))
        for (_,u,p),(_,v,q) in zip(group,group[1:]):
            for a in ARMS:
                target,delta = v-u,q[a]-p[a]
                out[a].update(n=1, stationary=int(target==0),spurious=int(target==0 and delta!=0),
                              correct=int(delta==target),changed=int(target!=0),
                              correct_change=int(target==delta!=0),reversed=int(target*delta < 0))
    return out


def transfer():
    import pklot
    from op_replay import frozen
    from op_transfer import prior, FIELDS, select
    rows = frozen()
    chosen = select()
    assert len(rows) == 144
    assert chosen == read(OUT/"hold.json")
    for r,h in zip(rows,chosen,strict=True):
        assert all(r[k]==v for k,v in h.items())
    old = prior()
    for k in FIELDS:
        key = {r[k] for r in rows}
        assert len(key) == len(rows) and not key.intersection({r[k] for r in old})
    refs = fresh_labels(rows)
    out = dict(prior=len(old), shared=0, blocks=36, frames=len(rows), parts={},
               transitions=sequence(rows,refs))
    for s in pklot.PK_SOURCES:
        group = [r for r in rows if r["source"]==s]
        out["parts"][s] = summarize("transfer",group,refs)
        out["parts"][s]["days"] = len({r["day"] for r in group})
    return out


def dedup(array):
    kept = []
    for i in np.argsort(-array[:,4],kind="stable"):
        if not (iou(array[i:i+1],array[kept]) >= .90).any():
            kept.append(i)
    # Preserve source order for stable assignments.
    return array[sorted(kept)]


def sensitivity(rows):
    stats = Counter()
    per_tag = defaultdict(Counter)
    for r in rows:
        base = boxes(r["base"])
        for v in r["offers"]:
            o = dict(q=np.array(v["q"]),owner=v["owner"])
            back = [project(z,np.array(v["rect"]),k==1) for k,z in enumerate(v["raw"])]
            vote = decision(base,o,back,v["possible"])
            assert vote==v["vote"]
            distinct = [dedup(b) for b in back]
            revised = decision(base,o,distinct,v["possible"])
            c = dict(offers=1, inputs=4, boxes=sum(map(len,back)), removed=sum(map(len,back))-sum(map(len,distinct)),
                     z_changes=int(vote["Z"]!=revised["Z"]), p_changes=int(vote["P"]!=revised["P"]),
                     p=int(vote["P"]), lost=int(vote["P"] and not revised["P"]),
                     gained=int(revised["P"] and not vote["P"]), no_sham=int(not v["possible"]))
            per_tag[v["tag"]].update(c)
            stats.update(c)
    return dict(total=stats, groups=per_tag)


def run():
    from op_replay import frozen
    result = {s:sensitivity(sealed(s)) for s in DOMAINS}
    result["transfer"] = sensitivity(frozen())
    return result


if __name__ == "__main__":
    import sys
    for label in sys.argv[1:]:
        report = {"sensitivity":run, "transfer":transfer}[label]()
        save(OUT/(label+"-summary.json"),report,True)
        if label=="transfer":
            print(label,report["frames"],report["transitions"]["P"],flush=True)
        else:
            print({k:v["total"] for k,v in report.items()},flush=True)
