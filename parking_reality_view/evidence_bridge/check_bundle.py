"""Check only the public EB01 package. Standard library, no detector, no data access."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import math
import re
import struct
import subprocess

if not __debug__:
    raise RuntimeError("Use Python without -O")

SRC = Path(__file__).resolve().parent
ROOT = SRC.parents[1]
REP = SRC.parent / "reports/evidence-bridge"
BASELINE = "cb40e57ba7549c50083361ddfc4af419edf8ede5"
SOURCE = set("""
.gitattributes README.md PROTOCOL_ko.md FOLLOWUP_ko.md localio.py early.py sequence.py
causal.py connections.py places.py neighbours.py score_places.py score_series.py evaluate.py
audit_places.py audit_times.py audit.py diagnose.py demo.py test_bridge.py test_neighbours.py
check_bundle.py
""".split())
OUTPUT = set("""
.gitattributes README.md journal.md validation.md sha256sums.txt code_sha256.txt
metrics.json audit.json index.html comparison.mp4 media.json overview.png links.png
""".split())
HASHES = ("code_sha256.txt", "sha256sums.txt")
ARMS = ("S", "D", "H", "M", "U")
LINKS = ("R", "O", "Y", "N", "B", "T", "TN")


def read(p):
    return p.read_text(encoding="utf8")


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def exact_inventory():
    assert {p.name for p in REP.iterdir()} == OUTPUT, "Unexpected or missing report artifact"
    assert {p.name for p in SRC.iterdir() if p.name != "__pycache__"} == SOURCE
    assert all(p.is_file() and not p.is_symlink() for p in files())


def files():
    return [SRC/k for k in sorted(SOURCE)] + [REP/k for k in sorted(OUTPUT)]


def manifest(p, names):
    return "".join(f"{digest(p/name)}  {name}\n" for name in sorted(names))


def manifests(write):
    for p, names, dest in ((SRC, SOURCE, HASHES[0]), (REP, OUTPUT-{HASHES[1]}, HASHES[1])):
        listing = manifest(p, names)
        if write:
            (REP/dest).write_bytes(listing.encode())
        assert (REP/dest).read_bytes() == listing.encode(), "Manifest mismatch: "+dest


def check_links():
    n = 0
    for p in files():
        if p.suffix != ".md":
            continue
        for url in re.findall(r"\]\(([^)]+)\)", read(p)):
            if url.startswith("https://"):
                continue
            target = (p.parent/url.split("#")[0]).resolve()
            assert target.is_relative_to(ROOT) and target.is_file(), (p.name, url)
            n += 1
    return n


def text_guard(raw):
    s = raw.decode("utf8")
    # Reject residential machine paths, opaque images, secrets and raw coordinates in exports.
    denied = (r"[a-z]:[\\/]+Users[\\/]", r"(?i)BEGIN [A-Z ]*PRIVATE KEY", r"data:image/\w+;base64,",
              r"\bgh[pousr]_[0-9A-Za-z]{30,}", r"https?://[^/\s]+:[^/\s]+@", r"\bAKIA[A-Z0-9]{16}\b")
    assert not any(re.search(part, s) for part in denied), "Review non-public content"


def safe_json(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert re.fullmatch(r"[a-zA-Z0-9_.-]+", k)
            assert k.lower() not in ("latitude", "longitude", "frame_id", "file_path", "filename", "ocr",
                                     "xyxy", "boxes", "coords", "coordinates", "timestamp", "vehicle_id")
            safe_json(v)
    elif isinstance(obj, list):
        assert len(obj) <= 12
        for x in obj:
            safe_json(x)
    elif isinstance(obj, str):
        assert (re.fullmatch(r"[0-9a-f]{7}|[0-9a-f]{64}|\d+\.\d+\.\d+(\+cu\d+)?", obj)
                or obj in ARMS or obj in "A_S A_U A_W I_S I_U I_W B_NMS_W EB01 h264".split()), obj
    elif obj is not None:
        assert isinstance(obj, (float, bool, int)) and math.isfinite(obj)


def history():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)
    git("merge-base", "--is-ancestor", BASELINE, "HEAD")
    allowed = {p.relative_to(ROOT).as_posix(): p for p in files()}
    seen = set()
    blobs = set()
    prev = BASELINE
    for revision in git("rev-list", "--reverse", BASELINE+"..HEAD").decode().splitlines():
        assert git("show", "-s", "--format=%P", revision).decode().strip() == prev
        changes = git("diff-tree", "-r", "--no-commit-id", "--no-renames", "--raw",
                      "--no-abbrev", prev, revision).decode().splitlines()
        assert changes
        for line in changes:
            details, name = line.split("\t")
            _, mode, _, oid, status = details.split()
            assert status in ("A", "M") and mode == "100644" and name in allowed, name
            if oid in blobs:
                continue
            raw = git("cat-file", "blob", oid)
            if name.endswith((".mp4", ".png", ".html")):
                assert raw == allowed[name].read_bytes()
            else:
                text_guard(raw)
                if name.endswith(".json"):
                    safe_json(json.loads(raw))
            seen.add(name)
            blobs.add(oid)
        prev = revision
    assert set(allowed) == seen, sorted(set(allowed)-seen)
    assert not git("status", "--porcelain", "--untracked-files=normal")
    assert all(git("show", "HEAD:"+k) == p.read_bytes() for k, p in allowed.items())
    print("Publication history:", len(seen), "paths;", len(blobs), "reviewed incremental blobs")


def graph_stats(p, appendix, report):
    assert (p["configurations"], p["observed"], p["bundles"], p["rated"]) == (84, 81, 4572, 4571)
    assert (p["anchors"], p["mapped"], p["strict"], p["annotated_pairs"]) == (578, 313, 304, 199)
    assert p["fit_frames"]+p["test_frames"] == 4073
    methods = p["methods"]
    assert set(methods) == set(LINKS)
    for name, arm in methods.items():
        total, links, strata = arm["all"], arm["links"], arm["strata"]
        n = total["n"]
        assert n == p["rated"]
        assert total["exact_count"] == total["joint"]+total["wrong_at_exact"]
        assert total["joint"] <= total["exact_locations"] <= n
        assert total["total"] == total["known_count"]+total["unknown_only"]
        assert total["unlocated_raw"] == total["unverified_collapse"]+total["unknown_only"]
        assert total["total"]-total["truth"] == (
            total["unknown_only"]+total["remaining_duplicates"]+total["seen_on_free"]
            - total["missed_occupied"]-total["collapsed_different"])
        assert total["active"]-total["total"] == (
            total["correct_collapse"]+total["collapsed_different"]+total["unverified_collapse"])
        for group in ("links", "strict", "added", "added_strict", "added_ever_simultaneous"):
            link = arm[group]
            assert link["n"] == link["same"]+link["different"]+link["unknown"]
        for k in links:
            assert links[k] == methods["R"]["links"][k]+arm["added"][k]
        for chunk in (total, *strata.values()):
            assert chunk["mae"] == chunk["abs_error"]/chunk["n"]
            assert chunk["mapped_mae"] == chunk["mapped_error"]/chunk["n"]
        for partition in (("conflict", "consistent"), ("same_minute", "lag_1_5"),
                          tuple(f"D{i}" for i in range(1, 9))):
            for k in strata["D1"]:
                if k not in ("mae", "mapped_mae"):
                    assert total[k] == sum(strata[d][k] for d in partition)
        assert strata["same_consistent"]["n"] <= strata["same_minute"]["n"]
        values = [total[k] for k in ("correct_collapse", "collapsed_different",
                                       "unverified_collapse", "remaining_duplicates")]
        triple = " / ".join(str(links[i]) for i in ("same", "different", "unknown"))
        line = "|"+name+("¹" if name in ("T", "TN") else "")+"|"+triple+"|"
        line += "|".join(f"{i:,}" for i in values)
        line += (f"|{total['mae']:.3f}|{total['mapped_mae']:.3f}|"
                 f"{total['exact_locations']}|{total['exact_count']}|")
        assert line in appendix, line
        if name in ("R", "B", "T"):
            part = (f"|{links['same']}|{links['different']}|{links['unknown']}|{total['mae']:.3f}|"
                    f"{total['mapped_mae']:.3f}|{total['exact_locations']}|"
                    f"{total['exact_count']}|{total['joint']}|")
            assert part in report
    for name, negative in (("B", "N"), ("T", "TN")):
        c = methods[name]
        r = methods["R"]
        checks = dict(wrong_links=c["links"]["different"] <= r["links"]["different"],
                      wrong_merge=c["all"]["collapsed_different"] <= r["all"]["collapsed_different"],
                      extra_links=c["links"]["same"] > r["links"]["same"],
                      negative=c["added"]["same"] > methods[negative]["added"]["same"],
                      count=c["all"]["abs_error"] < r["all"]["abs_error"],
                      location=c["all"]["exact_locations"] > r["all"]["exact_locations"])
        assert p["gates"][name] == {"checks": checks, "passed": all(checks.values())}
    assert not p["gates"]["B"]["passed"] and p["gates"]["T"]["passed"]


def temporal(s, diagnosis, appendix, report):
    assert all(s[k] is None for k in ("unique_vehicles", "facility_total", "ground_positions"))
    m, ep = s["methods"], s["transfer"]
    assert set(m) == set(ARMS)
    for name, arm in m.items():
        overall = arm["overall"]
        near = arm["proximity"]
        assert (overall["n"], overall["delta_n"], overall["changed"], overall["unchanged"]) == (372, 369, 31, 338)
        assert arm["stream"]["panel_ticks"] == 7383 and arm["stream"]["panel_steps"] == 7380
        assert len(arm["panels"]) == 3 and len(arm["blocks"]) == 4
        for part in (overall, *arm["panels"], *arm["blocks"]):
            assert part["n"] == part["exact"]+part["over"]+part["under"]
            assert part["mae"] == part["abs_error"]/part["n"]
            assert part["delta_error"] == part["changed_error"]+part["unchanged_error"]
            assert part["delta_n"] == part["changed"]+part["unchanged"]
            assert part["changed"] == part["sign"]+part["reversed"]+part["missed"]
            assert part["delta_mae"] == part["delta_error"]/part["delta_n"]
        for k in overall:
            if k not in ("mae", "delta_mae"):
                assert overall[k] == sum(row[k] for row in arm["panels"])
        for k in ("abs_error", "exact", "better", "worse"):
            assert overall[k] == sum(row[k] for row in arm["blocks"])
        assert near["near12"] <= near["near20"] <= near["near30"] <= near["OCCUPIED"] == 45
        assert near["NOT_VISIBLE"] == 2
        values = [f"{overall['mae']:.3f}", overall["exact"], overall["sign"], overall["exact_change"],
                  overall["spurious"], arm["exact_triple"]]
        part = "|".join(map(str, values))
        assert part in report.replace("**", ""), name
        times = (f"|{name}|{overall['abs_error']}|{overall['better']} / {overall['worse']}|"
                 f"{overall['changed_error']} / {overall['unchanged_error']}|{overall['delta_mae']:.3f}|"
                 f"{overall['sign']} / {overall['reversed']} / {overall['missed']}|"
                 f"{arm['stream']['jumps']:,}|{arm['stream']['one_tick_return']:,}|")
        assert times in appendix, times
    for split, modes in ep.items():
        assert set(modes) == set(ARMS if split == "late" else ARMS[:-1])
        for name, row in modes.items():
            all_ = row["all"]
            assert all_["n"] == 726
            assert row["files"]["n"] == (649 if split == "late" else 520)
            for k in ("n", "pred", "truth", "tp", "abs_error", "joint", "exact", "gained", "lost"):
                assert all_[k] == row["files"][k]+row["missing"][k]
                assert all_[k] == sum(row[f"view_{j}"][k] for j in range(1, 7))
            for k, cell in row.items():
                if k == "triples":
                    assert cell["all"]["n"] == 2420 and cell["files"] == cell["positive"]
                    continue
                assert cell["tp"]+cell["fp"] == cell["pred"]
                assert cell["tp"]+cell["fn"] == cell["truth"]
                denominator = cell["truth"]+cell["pred"]
                assert cell["f1"] == (2*cell["tp"]/denominator if denominator else None)
                assert cell["mae"] == cell["abs_error"]/cell["n"]
                assert cell["joint"] == cell["exact"]-cell["wrong_at_exact"]
                assert cell["joint"] == modes["S"][k]["joint"]+cell["gained"]-cell["lost"]
            prefix = "앞" if split == "early" else "뒤"
            line = (f"|{prefix}|{name}|{all_['pred']:,}|{all_['tp']:,}|{all_['fp']:,} / {all_['fn']:,}|"
                    f"{all_['f1']:.4f}|{all_['mae']:.3f}|{all_['exact']}|{all_['joint']}|")
            assert line in appendix, line
    for k in ("D", "H", "M"):
        a, b = m[k]["overall"], m["S"]["overall"]
        checks = dict(mae=a["abs_error"] < b["abs_error"], delta_mae=a["delta_error"] < b["delta_error"],
                      sign=a["sign"] >= b["sign"], exact_change=a["exact_change"] >= b["exact_change"],
                      spurious=a["spurious"] <= b["spurious"],
                      near20=m[k]["proximity"]["near20"] >= m["S"]["proximity"]["near20"])
        for name, modes in ep.items():
            for var in ("f1", "joint"):
                checks[name+"_"+var] = modes[k]["all"][var] >= modes["S"]["all"][var]
        assert s["gates"][k] == dict(checks=checks, passed=all(checks.values()))
    for target, n in (("EB01", 5), ("extended", 12)):
        row = diagnosis[target]
        assert len(set(row["arms"])) == n and row["triple_one_choice"] <= row["triple_panel_switch"]
        assert row["triple_panel_switch"] <= min(row["exact_possible"])
        assert (f"|{row['exact_possible'][0]}|{row['exact_possible'][1]}|{row['exact_possible'][2]}|"
                f"{row['triple_panel_switch']}|{row['triple_one_choice']}|") in report


def media_and_audit(data, audit, media):
    assert audit["metrics"] == digest(REP/"metrics.json")
    assert audit["mismatches"] == 0
    assert audit["places"]["scored_counts"] == 4571*7
    assert audit["places"]["predicted_counts"] == 4572*7
    assert audit["epfl"]["panels"] == 726*9 and audit["epfl"]["triples"] == 2420*9
    assert audit["site"]["panel_counts"] == 372*5 and audit["site"]["transitions"] == 369*5
    for k, value in (data["evaluation"] | audit["implementation"]).items():
        assert k in SOURCE and value == digest(SRC/k)
    assert media["page_checks"] == 24*len(media["windows"]) == 120
    assert media["navigation"] == 4 and media["external_requests"] == 0
    html = read(REP/"index.html")
    embedded = re.search(r'<script id="record" type="application/json">(.*?)</script>', html, re.S)
    assert json.loads(embedded.group(1)) == (data | dict(audit=audit))
    assert "default-src 'none'" in html and not re.search(r"(?:https?://|<iframe|<img |fetch\()", html)
    assert media["sha256"] == digest(REP/"comparison.mp4")
    assert media["streams"] == 1 and not media["audio"] and media["codec"] == "h264"
    assert media["decoded"] == media["duration_seconds"]*media["fps"] == 648
    assert (REP/"comparison.mp4").read_bytes()[4:8] == b"ftyp"
    for img in ("overview.png", "links.png"):
        raw = (REP/img).read_bytes()
        assert raw.startswith(bytes.fromhex("89504e470d0a1a0a"))
        assert struct.unpack(">II", raw[16:24]) == (media["width"], media["height"]) == (1600, 900)


def main():
    ap = ArgumentParser()
    ap.add_argument("--write", action="store_true", help="publisher only: write both checksums")
    ap.add_argument("--history", action="store_true", help="full checkout: audit every new commit")
    args = ap.parse_args()
    for path in files():
        if path.name in HASHES and args.write:
            continue
        if path.suffix not in (".mp4", ".png"):
            text_guard(path.read_bytes())
    data, audit, media = [json.loads(read(REP/f)) for f in ("metrics.json", "audit.json", "media.json")]
    for item in (data, audit, media):
        safe_json(item)
    assert data["study"] == "EB01" and data["baseline"] == BASELINE[:7]
    appendix, report = read(REP/"validation.md"), read(REP/"README.md")
    graph_stats(data["places"], appendix, report)
    temporal(data["series"], data["diagnostic"], appendix, report)
    media_and_audit(data, audit, media)
    if args.write:
        manifests(True)
    exact_inventory()
    manifests(False)
    count = check_links()
    if args.history:
        history()
    print(f"EB01 OK: {len(SOURCE)} source + {len(OUTPUT)} report files, {count} local links; "
          "counts, dates, locations, transfers, gates, media, code and hashes verified")


if __name__ == "__main__":
    main()
