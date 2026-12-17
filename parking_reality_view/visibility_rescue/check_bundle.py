"""Public, standard library only. Recompute aggregate identities, links and the chain of custody."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from demo import html

if not __debug__:
    raise ValueError("Enable assertions")
CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
REPORT = ROOT / "reports/visibility-rescue"
INDEX = REPORT / "sha256sums.txt"
PROGRAMS = set("""aligned ambiguity common companion demo export field fresh fusion groups low predict probe
                  public_eval review_check run_local test_visibility threshold_control vr_audit check_bundle""".split())
SOURCE = {k + ".py" for k in PROGRAMS} | {".gitattributes", "README.md", "brief.html", "PROTOCOL_ko.md",
                                         "SUPPLEMENT_ko.md", "AMBIGUITY_ko.md"}
PACK = {".gitattributes", "README.md", "validation.md", "journal.md", "metrics.json", "audit.json",
        "index.html", "field.png", "graph.png", "comparison.mp4"}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def checksum_table():
    rows = {}
    for directory, expected in ((CODE, SOURCE), (REPORT, PACK)):
        names = {p.name for p in directory.iterdir() if p != INDEX and p.name != "__pycache__"}
        assert names == expected, (names - expected, expected - names)
        for name in names:
            p = directory / name
            assert p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(ROOT)
            assert 0 < p.stat().st_size <= 5_000_000
            key = p.relative_to(ROOT).as_posix()
            rows[key] = sha(p)
            if name.endswith((".png", ".mp4")):
                continue
            text = p.read_text(encoding="utf8")
            if name == "check_bundle.py":
                continue  # the privacy scan literals occur in this script itself
            for token in (":\\Users\\", "/Users/", "/home/", "-----BEGIN PRIVATE", "ghp_", "github_pat_"):
                assert token.lower() not in text.lower(), key
            if name.endswith(".md"):
                for match in re.findall(r"\]\(([^)]+)\)", text):
                    if match.startswith(("https://", "#")):
                        continue
                    target = (directory / match.split("#")[0]).resolve()
                    assert target.is_relative_to(ROOT.parent) and (target.exists() or target == INDEX), match
    return "".join(rows[k]+"  "+k+"\n" for k in sorted(rows))


def reject_private(node):
    forbidden = {"key", "filename", "id", "ids", "pts", "box", "boxes", "frames_by_id", "path",
                 "pixel", "timestamp", "coords", "active", "device", "address", "latitude", "longitude"}
    if isinstance(node, dict):
        assert not forbidden.intersection(node)
        for x in node.values():
            reject_private(x)
    if isinstance(node, list):
        assert len(node) <= 12
        for x in node:
            reject_private(x)


def verify():
    m = json.loads((REPORT / "metrics.json").read_bytes())
    audit = json.loads((REPORT / "audit.json").read_bytes())
    reject_private(m)
    reject_private(audit)
    for k, v in audit["code"].items():
        target = (ROOT / k).resolve()
        assert target.is_relative_to(ROOT) and target.is_file() and sha(target) == v, k
    assert m["study"] == "VR01" and m["parent"] == "628f9ce"
    assert not m["passed"] and len(m["tests"]) == 15 and sum(m["tests"].values()) == 8
    assert (REPORT / "index.html").read_bytes() == html().encode("utf8")
    f, g, public = m["field"], m["graph"], m["image"]
    for name, count in (("dev", 30), ("hold", 94), ("all", 124)):
        for arm, row in f[name].items():
            pooled = row["pooled"]
            assert row["times"] == count and pooled["n"] == count*3
            assert row["exact_sum"] == row["triple"] + row["total_only"]
            assert pooled["steps"] == 3*(count-1)
            assert pooled["exact"] + pooled["under"] + pooled["over"] == pooled["n"]
            assert pooled["missed"] + pooled["reversed"] + pooled["sign"] == pooled["changed"]
            for key in ("ae", "delta_ae", "exact", "over", "under", "spurious", "changed", "sign"):
                assert sum(z[key] for z in row["panels"]) == pooled[key]
            if name == "all":
                for key in ("ae", "n", "exact", "under", "over"):
                    assert pooled[key] == sum(f[k][arm]["pooled"][key] for k in ("dev", "hold"))
            if name == "hold" and arm in f["contribution"]:
                for i, stats in enumerate(f["contribution"][arm]):
                    delta = row["panels"][i]["ae"] - f[name]["U"]["panels"][i]["ae"]
                    assert delta == stats["excess"] - stats["deficit_filled"]
    assert [f["all"][s]["pooled"]["ae"] for s in ("S", "U", "M")] == [337, 306, 309]
    assert [f["hold"][s]["pooled"]["ae"] for s in ("U", "T", "N")] == [217, 218, 195]
    assert [f["hold"][s]["triple"] for s in ("U", "T", "N")] == [0, 0, 5]
    for name, arms in public.items():
        if name == "epfl_triples":
            assert all(0 <= z["joint"] <= z["exact"] <= z["n"] == 1798 for z in arms.values())
            continue
        for arm, v in arms.items():
            assert v["extra"] + v["tp"] == v["pred"]
            assert v["missed"] + v["tp"] == v["truth"]
            assert v["joint"] + v["wrong_at_exact"] == v["exact"]
            assert v["joint75"] <= v["joint"] <= v["n"]
            assert round(2*v["tp"]/(v["truth"]+v["pred"]), 8) == v["f1"]
            assert round(v["ae"]/v["n"], 6) == v["mae"]
            if name == "pk":
                for key in ("ae", "pred", "truth", "tp", "joint"):
                    assert v[key] == sum(public[c][arm][key] for c in ("pucpr", "ufpr04", "ufpr05"))
    for part in ("all", "same", "lag"):
        for arm, z in g[part].items():
            assert z["total"] - z["truth"] == (z["unknown_only"] + z["remaining_duplicates"]
                   + z["seen_on_free"] - z["missed_occupied"] - z["collapsed_different"])
            assert z["local"] == z["total"] + z["correct_collapse"] + z["unverified_collapse"] + z["collapsed_different"]
            assert z["exact"] == z["joint"] + z["wrong_at_exact"]
            assert z["mae"] == round(z["ae"]/z["n"], 6)
            if part == "all":
                for key in ("n", "ae", "joint", "exact_locations", "unknown_only", "total", "truth"):
                    assert z[key] == g["same"][arm][key] + g["lag"][arm][key]
    assert g["all"]["S_standard"]["ae"] == 47564
    assert (g["all"]["S"]["ae"], g["all"]["J"]["ae"]) == (47665, 68478)
    assert sum(audit[k]["sparse_checks"] for k in ("pk", "epfl", "static")) == 41004
    assert audit["graph"]["union_find_checks"] == 13713
    assert all(audit[k]["mismatches"] == 0 for k in ("graph", "field", "static", "epfl", "pk", "review"))
    assert m["sensitivity"]["R"]["correctable"]["no_worse"] == 57
    assert all(not v["changed"] and v["n"] == 498 for v in audit["batch_control"]["control"].values())
    print("PASS: VR01 arithmetic, blind controls, public files, dashboard and code hashes")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true", help="Rebuild the manifest only after all checks")
    opt = p.parse_args()
    table = checksum_table()
    verify()
    if opt.write:
        INDEX.write_text(table, encoding="utf8", newline="\n")
    assert INDEX.read_bytes() == table.encode("utf8")
    print("PASS:", len(table.splitlines()), "SHA-256 entries, manifest excluded")
