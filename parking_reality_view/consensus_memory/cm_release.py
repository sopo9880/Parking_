"""Assemble allowlisted aggregate metrics. Defaults to an external staging folder."""
import argparse
from copy import deepcopy
import math

from vault import OUT, REPORT, read, save, verify, parents, sha, MODELS

PUBLISH = ("field", "external", "stress", "diagnostic")


def public_shape(data):
    if isinstance(data, dict):
        for k, v in data.items():
            assert k.replace("_", "").isalnum() and k.isascii()
            assert k.lower() not in {"key","filename","path","pixel","image","day","sha","timestamp","offset",
                                     "xyxy","points_raw","boxes","truth_rows","scene_id","camera_id","lat","lon"}
            public_shape(v)
    elif isinstance(data, list):
        assert len(data) <= 6
        for v in data:
            public_shape(v)
    elif data is not None:
        assert type(data) in (int, float, bool) and math.isfinite(data)


def combine():
    parents("vr", "probe", "pk")
    for name in ("selection", "cm_site", "cm_epfl", "cm_noise", "witness", *("noise_"+n for n in MODELS)):
        verify(name)
    data = {k:read(OUT/(k+".json")) for k in PUBLISH}
    audit = {k:read(OUT/("audit_"+k+".json")) for k in ("field", "epfl", "distinct", "public")}
    assert all(a["mismatches"] == 0 for a in audit.values())
    data["inference"] = dict(primary={n:{k:verify("noise_"+n)[k] for k in ("n","seconds")} for n in MODELS},
                             witness={k:verify("witness")[k] for k in ("calls","seconds")})
    f = data["field"]
    h, u = f["hold"]["H"], f["hold"]["U"]
    e, s = data["external"]["results"]["all"], data["stress"]["results"]
    for a in ("D", "H", "U"):
        obs = data["diagnostic"]["stress"]["scores"]["all"][a]
        assert all(obs[k] == s["case"][a][k] for k in ("ae", "tp", "joint", "spurious", "n", "truth"))
    def noninferior(g):
        b, w = g["U"], g["H"]
        return w["tp"]*(b["pred"]+b["truth"]) >= b["tp"]*(w["pred"]+w["truth"])
    rules = dict(
        site_quantity=h["pooled"]["ae"] <= 195 and 5*h["panels"][0]["ae"] <= 4*u["panels"][0]["ae"]
                      and all(h["panels"][i]["ae"] <= u["panels"][i]["ae"]+5 for i in (1,2))
                      and h["triple"] >= 5,
        site_dynamics=h["pooled"]["spurious"] <= 108 and h["pooled"]["sign"] >= 11
                      and h["pooled"]["exact_change"] >= 7,
        positive_preserved=f["review"]["H"]["near20"] >= 39,
        positive_increment=f["review"]["H"]["near20"] > 39 and f["review"]["H"]["from_added"] > 0,
        timing=10*f["shifts"]["H"]["strictly_won"] >= 9*93,
        epfl_f1=noninferior(e), epfl_joint=e["H"]["joint"] >= e["U"]["joint"],
        epfl_mae=e["H"]["ae"] <= e["U"]["ae"])
    for name in ("case", "control", "fresh"):
        rules[name+"_f1"] = noninferior(s[name])
        for scope, table in (("all", data["stress"]["all_views"]), ("roi", s)):
            rules[name+"_"+scope+"_changes"] = table[name]["H"]["spurious"] <= table[name]["U"]["spurious"]
    data.update(criteria=rules)
    assert not all(rules.values())
    public_shape(data)
    public_shape(audit)
    return data, audit


def comparable(data):
    result = deepcopy(data)
    result["field"].pop("runtime_ms")
    for v in result["inference"]["primary"].values():
        v.pop("seconds")
    result["inference"]["witness"].pop("seconds")
    return result


def run(release):
    info, audit = combine()
    destination = REPORT if release else OUT/"aggregates"
    if not release and (REPORT/"metrics.json").exists():
        assert comparable(read(REPORT/"metrics.json")) == comparable(info)
        assert read(REPORT/"audit.json") == audit
        print("All published values and audits reproduced (latency excluded)")
    for item, doc in (("metrics", info), ("audit", audit)):
        save(destination/(item+".json"), doc, True)
    print("CM01 allowlisted aggregates:", sha(destination/"metrics.json")[:16], info["criteria"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--release", action="store_true", help="Explicitly update local report aggregates")
    run(p.parse_args().release)
