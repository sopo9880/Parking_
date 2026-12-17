"""Post-score diagnosis, not a rule: where did the carried boxes originate?"""
from collections import Counter, defaultdict
from pa_predict import forecast
from pa_io import WORK, np,save
from pa_core import boxes, match, iou
from pa_public import annotation_sets, new_labels, inside


def spatial(q, r, refs):
    key = (r["source"],r["key"])
    if key not in refs:
        return "unlabeled"
    gt, roi = refs[key]
    if not inside(q,roi)[0]:
        return "unlabeled"
    top = iou(q,gt).max(initial=0)
    return "hit" if top>=.50 else "clear" if top<.20 else "edge"


def inspect(subject):
    rows = forecast(subject)
    refs = new_labels(rows) if subject=="fresh" else annotation_sets(subject,rows)
    units = defaultdict(list)
    for r in rows:
        units[r["unit"]].append(r)
    results = {k:Counter(hit=0,edge=0,clear=0) for k in ("two", "one", "none", "unknown")}
    apparent, blocked = Counter(),Counter()
    for grid in units.values():
        for i,r in enumerate(grid):
            keep = len(r["arms"]["R"])-len(r["trace"]["deferred"])
            carried = boxes(r["arms"]["T"])[keep:]
            for obs in carried:
                q = obs[None]
                current = spatial(q,r,refs)
                if current=="unlabeled":
                    continue
                age,idx = next((age,j) for age,j,ok in r["trace"]["candidates"]
                               if ok and np.array_equal(obs,grid[i-age]["arms"]["R"][j]))
                assert i-age-1>=0
                last, penultimate = grid[i-age],grid[i-age-1]
                x,y = boxes(last["arms"]["R"]),boxes(penultimate["arms"]["R"])
                a,b = match(x,y,.55)
                k = dict(zip(a,b,strict=True))[idx]
                prior = [spatial(q,last,refs),spatial(y[k:k+1],penultimate,refs)]
                bucket = "unknown" if "unlabeled" in prior else ("none","one","two")[prior.count("hit")]
                results[bucket][current] += 1
                apparent["single_gap" if age==1 else "double_gap"] += 1
                if all(z=="clear" for z in prior) and current=="clear":
                    apparent["clear_all_three"] += 1
            for j in r["trace"]["deferred"]:
                q = boxes(r["arms"]["R"])[j:j+1]
                if spatial(q,r,refs)!="hit":
                    continue
                blocked["at_least_one_hit"] += 1
                if i+1<len(grid):
                    nxt = grid[i+1]
                    if spatial(q,nxt,refs)=="hit":
                        blocked["same_area_annotated_next"] += 1
                        blocked["same_area_output_next"] += int(
                            (iou(q,boxes(nxt["arms"]["T"]))>=.50).any())
    return dict(carried=results,diagnostics=apparent,deferred=blocked)


if __name__=="__main__":
    report = {s:inspect(s) for s in ("epfl","fresh")}
    save(WORK/"lineage.json",report,True)
    for s,r in report.items():
        print(s,r)
