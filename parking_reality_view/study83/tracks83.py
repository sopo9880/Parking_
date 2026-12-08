"""Export explicit per-vehicle observation trajectories for later local review."""
import argparse
from collections import defaultdict
from pathlib import Path

from frames82 import VIEWS,save
from observe83 import put,stream


def main(source,output):
    output.mkdir(parents=True,exist_ok=True)
    for tile in VIEWS:
        entities={name:defaultdict(list) for name in ("C","D")}
        for row in stream(source/f"{tile}.jsonl"):
            for name,group in entities.items():
                for key,objects in row[name].items():
                    for obj in objects:
                        group[obj["id"]].append({"frame":row["frame"],"group":key,**{
                            k:obj[k] for k in ("box","contact","state","class","rgb","confidence",
                            "velocity_px_s","parked_seconds","last_observed_seconds","reason","outline_kind")}})
        with (output/f"{tile}.jsonl").open("w",encoding="utf-8") as file:
            for name,group in entities.items():
                for identity,series in group.items():
                    put(file,{"camera":tile,"engine":name,"unique_within_camera_ID":identity,
                              "object_samples":series,"box_units":"panel pixels","contact_type":"box-bottom proxy"})
    save(output/"manifest.json",{"source":"Study 83 evaluation trace","units":"pixel and seconds",
                           "location_note":"Observations and estimates stored with explicit group tags."})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    main(**vars(p.parse_args()))
