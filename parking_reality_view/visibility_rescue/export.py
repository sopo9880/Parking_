"""Public aggregate export. Never copy per-image keys or hashes to the report."""
from common import HERE, ROOT, WORK, REPORT, read, save, consume, inputs


def result():
    a = consume("vr")
    b = consume("pk")
    p = consume("probe")
    consume("review")
    f = read(WORK / "field_scores.json")
    images = {k: v for stem in ("pk", "epfl", "static")
              for k, v in read(WORK / (stem + "_scores.json")).items()}
    graph = read(WORK / "graph_scores.json")
    u, t = [f["hold"][s] for s in ("U", "T")]
    pu, pt = u["pooled"], t["pooled"]
    s, j = graph["all"]["S"], graph["all"]["J"]
    def preserved(camera, new, old, metric):
        return images[camera][new][metric] >= images[camera][old][metric]
    gates = dict(first=5*t["panels"][0]["ae"] <= 4*u["panels"][0]["ae"],
                 total=10*pt["ae"] <= 9*pu["ae"],
                 other=all(t["panels"][k]["ae"] <= u["panels"][k]["ae"]+5 for k in (1, 2)),
                 triple=t["triple"] > u["triple"], direction=pt["sign"] >= pu["sign"],
                 magnitude=pt["exact_change"] >= pu["exact_change"], false_change=pt["spurious"] <= pu["spurious"],
                 near=f["review"]["T"]["near20"] >= f["review"]["U"]["near20"],
                 pk_views=all(preserved(c, "J", "S", "f1") and images[c]["J"]["ae"] <= images[c]["S"]["ae"]
                              for c in ("pucpr", "ufpr04", "ufpr05")),
                 pk_joint=preserved("pk", "J", "S", "joint"),
                 epfl=all(preserved("epfl", "T", "U", m) for m in ("f1", "joint")),
                 cnr_ae=j["ae"] < s["ae"], cnr_joint=j["joint"] > s["joint"],
                 cnr_known=j["collapsed_different"] <= s["collapsed_different"],
                 cnr_unverified=j["unverified_collapse"] <= s["unverified_collapse"])
    detail = dict(pk_selection=b["selection"], pk_seconds=b["seconds"],
                  torch=b["config"]["python_torch"], ultralytics=b["config"]["ultralytics"],
                  vr_runtime=a["runtime"], probe_arms=p["frames"],
                  changed_when_filtering_low=p["nonidentical_high"],
                  seconds_low={n: round(consume("low_" + n)["seconds"], 2) for n in ("B_NMS", "A", "I")})
    return dict(study="VR01", parent="628f9ce", protocol="42dc2fd", frozen="c23a733", supplement="8b1f9fe",
                field=f, image=images, graph=graph, tests=gates, passed=all(gates.values()), run=detail,
                review=read(WORK / "review_scores.json"), review_protocol="a4817d9",
                sensitivity=read(WORK / "sensitivity.json"))


def run():
    data = result()
    print(data["tests"])
    audits = {k: read(WORK / f"verify_{k}.json") for k in ("field", "graph", "epfl", "static", "pk", "review")}
    assert not any(row["mismatches"] for row in audits.values())
    consume("aligned")
    audits["threshold_control"] = read(WORK / "threshold_control.json")
    batch = read(WORK / "batch_control.json")
    assert all(v["n"] == 498 and not v["changed"] for v in batch["control"].values())
    for arm, entry in batch["hold"].items():
        assert entry.pop("near20") == data["field"]["review"][arm]["near20"]
        assert entry == data["field"]["hold"][arm]
    audits["batch_control"] = dict(control=batch["control"], unchanged_hold=["L", "W"])
    audits["code"] = inputs(*sorted(HERE.glob("*.py")), HERE / "brief.html", HERE / "SUPPLEMENT_ko.md", HERE / "AMBIGUITY_ko.md")
    save(REPORT / "metrics.json", data, True)
    save(REPORT / "audit.json", audits, True)


if __name__ == "__main__":
    run()
