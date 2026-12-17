"""Only approved aggregate counters. Private files are never copied to the repository."""
from check_bundle import arithmetic
from pa_io import WORK, ROOT, read, save


def combined():
    data = {s:read(WORK/(s+"-score.json")) for s in ("site","epfl","fresh")}
    extra = read(WORK/"w-score.json")
    for s in data:
        prev = data[s]
        added = extra[s]
        targets = ("dev","hold","points") if s=="site" else ("scores","transitions","triples")
        for key in targets:
            for arm,c in added[key].items():
                if arm in prev[key]:
                    assert c==prev[key][arm]
                else:
                    prev[key][arm] = c
        if s=="site":
            prev["w_paired"] = added["paired"]
        else:
            prev["w_intervals"] = added["intervals"]
            prev["w_additional"] = added["additional"]
            for group,obs in added["per_source"].items():
                prev["per_source"][group].update(obs)
    data["extension"] = extra["extension"]
    data["trace"] = read(WORK/"lineage.json")
    data["audit"] = read(WORK/"crosscheck.json")
    return data


if __name__=="__main__":
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument("--export",action="store_true")
    args = cli.parse_args()
    data = combined()
    arithmetic(data)
    path = ROOT/"reports/persistence-audit/metrics.json"
    if args.export:
        save(path,data,True)
    assert read(path)==data
    print("Public counters verified",path.stat().st_size,"bytes")
