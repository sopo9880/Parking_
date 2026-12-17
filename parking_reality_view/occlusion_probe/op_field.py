"""Site measurements. Read the truth only after the intervention stream has been closed."""
from collections import Counter, defaultdict
from op_replay import sealed
from op_inputs import OUT, save
from op_core import ARMS, compose, boxes, np, match, iou
from cm_field import chunk, shifts
from score_series import references


def funnel(records):
    groups = defaultdict(Counter)
    for r in records:
        for o in r["offers"]:
            v = o["vote"]
            counts = dict(n=1, candidate=int(v["clear_any"]), residual=int(v["clear_residual"]),
                          owner=int(v["clear_owner"] and o["owner"] is not None),
                          control_possible=int(o["possible"]), crop=int(v["Z"]), mirror=int(v["M"]),
                          sham=int(v["control"]), erased_owner=int(v["control"] and v["erase_owner"]),
                          accepted=int(v["P"]))
            groups[o["tag"]].update(counts)
            groups["total"].update(counts)
    return dict(groups)


def point_review(rows, panels, refs, camera, tests):
    from points import assignments
    seen, out = set(), defaultdict(Counter)
    for j, r in enumerate(rows):
        for point, pts, label in tests.get(r["key"], []):
            i = camera[point]
            if i != r["index"]:
                continue
            seen.add(r["key"])
            assert pts == round(r["t"], 6)
            for a, arr in panels[j].items():
                out[a][label] += 1
                if label != "OCCUPIED":
                    continue
                norm = (arr[:, :4]/[864, 486, 864, 486]).tolist()
                for d in (12, 20, 30):
                    hits, _ = assignments(norm, refs[str(i+1)]["points"], f"bottom{d}")
                    ok = point in hits
                    out[a][f"near{d}"] += int(ok)
                    if d == 20:
                        if a == "H":
                            hhit = ok
                        if a == "B":
                            bhit = ok
                        if a == "P":
                            out[a].update(gain_H=int(ok and not hhit), loss_H=int(not ok and hhit),
                                          gain_B=int(ok and not bhit), loss_B=int(not ok and bhit),
                                          added_hits=int(ok and hits[point]["index"] >= len(r["base"])))
    assert seen == set(tests) and len(seen) == 42 and out["U"]["OCCUPIED"] == 45
    return dict(out)


def hold_support(rows):
    """Upper diagnostic: could the H pair match *two* local boxes, ignoring other claimants?"""
    stats = Counter()
    for r in rows:
        for o in r["offers"]:
            if o["tag"] != "H":
                continue
            owner = r["base"][o["owner"]]
            from op_core import project
            a = boxes([owner, o["q"]])
            x = project(o["raw"][0], np.asarray(o["rect"]), False)
            sc = iou(a, x)
            y, _ = match(a, x)
            stats.update(n=1, either_parent=int((sc[0] >= .5).any()),
                         either_q=int((sc[1] >= .5).any()), pair=int(len(y) == 2),
                         unresolved=int(len(y) < 2), accepted=int(o["vote"]["P"]))
    return stats


def run():
    rows = sealed("site")
    y, refs, camera, tests = references()
    assert len(rows) == 498 and y.shape == (124, 3)
    panels = [compose(r) for r in rows]
    grid = [j for j, r in enumerate(rows) if r["grid"] is not None and r["grid"] % 20 == 0]
    grid.sort(key=lambda j:(rows[j]["grid"], rows[j]["index"]))
    assert [(rows[j]["grid"], rows[j]["index"]) for j in grid] == [(g*20, i) for g in range(124)
                                                                   for i in range(3)]
    series = {a:np.array([len(panels[j][a]) for j in grid], int).reshape(-1, 3) for a in ARMS}
    offset = np.rint(np.median(y[:30] - series["B"][:30], axis=0)).astype(int)
    series["Bias"] = np.maximum(series["B"]+offset, 0)
    report = {}
    for group, subset in (("dev", slice(30)), ("hold", slice(30, None))):
        report[group] = {a:chunk(x[subset], y[subset], series["B"][subset]) for a,x in series.items()}
    selected = [rows[j] for j in grid[90:]]
    report.update(heads=len(rows), reviewed=len(tests), points=point_review(rows, panels, refs, camera, tests),
                  bias=offset, all_candidates=funnel(rows), hold_candidates=funnel(selected),
                  hold_H=hold_support(selected), all_H=hold_support(rows),
                  panel_candidates=[funnel([r for r in selected if r["index"] == k]) for k in range(3)],
                  rolls={a:shifts(series[a][30:], y[30:], series["B"][30:]) for a in ("H", "P")})
    assert [report["hold"][a]["pooled"]["ae"] for a in ("U","B","H")] == [217,214,172]
    assert report["points"]["H"]["near20"] == 39 and report["all_H"]["n"] == 90
    assert report["hold_H"]["n"] == 42
    return report


if __name__ == "__main__":
    s = run()
    save(OUT / "field-summary.json", s, True)
    for a, row in s["hold"].items():
        print(a, row["pooled"]["ae"], row["triple"], row["pooled"]["spurious"],
              s["points"].get(a, {}).get("near20"))
    print(s["hold_candidates"])
    print(s["hold_H"])
