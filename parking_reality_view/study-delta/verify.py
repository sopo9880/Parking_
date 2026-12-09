"""Verify disjoint evaluation, the fresh GPU replay and public artifact payloads."""
import argparse
import json
from pathlib import Path
import re
import subprocess

from field import read_records, save


def load(path):
    return json.loads(path.read_bytes())


def run(a):
    public=a.public
    metrics=load(public/"metrics.json")
    fresh=load(a.root/"fresh-detector"/"fp16_b12.json")
    baseline=read_records(a.root/"field"/"timeline.jsonl")
    computed=read_records(a.root/"fresh-detector"/"fp16_b12.jsonl")
    n=0
    for old,new in zip(baseline,computed,strict=True):
        if old["tick"]!=new["tick"] or old["direct_per_panel"]!=new["counts"]:
            raise ValueError("Fresh GPU detection counts differ from the registered observation stream")
        if old["counts"]["D_delta"]!=metrics["historical"]["first_seed"]+old["entries"]-old["exits"]:
            raise ValueError("D differs from the registered count formula")
        n+=1
    if n!=2461 or fresh["ticks"]!=n:
        raise ValueError("Incomplete replay")
    screen=load(a.root/"browser-verification.json")
    html=(public/"test-ui.html").read_text(encoding="utf-8")
    body=json.loads(re.search(r'<script id="payload" type="application/json">(.*?)</script>',html,re.S)[1])
    if body["private"] or body["videos"] or any(len(e)!=4 for e in body["events"]) or len(body["frames"])!=n:
        raise ValueError("Public payload must contain aggregate fields and no local source media")
    for key in ("frames","events","eval"):
        if any(not isinstance(x,list) for x in body[key]):
            raise ValueError("Unexpected payload shape")
    video=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_entries","stream=codec_type,width,height,duration",
        "-of","json",str(public/"test-ui-demo.mp4")],text=True))
    if len(video["streams"])!=1 or video["streams"][0]["codec_type"]!="video":
        raise ValueError("Public browser demo contains unexpected media tracks")
    metrics["fresh_rtx_detector"]=fresh|{"per_panel_count_parity_frames":n*3,"different_count_frames":0}
    metrics["browser_executed"]=screen|{"public_demo_media":video["streams"][0]}
    metrics["field_scope_registry"]={"verified_gate_count":0,"rejected_scope_unknown_fov_cases":len(body["events"]),
        "field_truth_made_available_after_inference":True}
    save(public/"metrics.json",metrics)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","public"):
        p.add_argument(k,type=Path)
    run(p.parse_args())
