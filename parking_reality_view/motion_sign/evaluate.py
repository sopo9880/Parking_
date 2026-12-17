"""Score fixed signed trajectories. The public report contains only aggregates."""
from blind import TEST, DEV, ARMS, read, write, code, guard, locator, arm_data, load_scene
from sources import HERE, REPORT, store
from corpus import fingerprint
from measure import reference, measure
import argparse, gc, sys
import numpy as np


def run(fold):
    sys.addaudithook(guard)
    manifest=read(REPORT/f"{fold}-seal.json")
    if manifest["code"]!=code() or manifest["fold"]!=fold:
        raise ValueError("mismatched inference")
    out={}
    for number in TEST if fold=="test" else DEV:
        pin=manifest["records"][str(number)]
        raw=load_scene(number)
        labels,count,pins=reference(number)
        if raw.files!=pins or pins!=pin["pins"]:
            raise ValueError("different files")
        result={}
        for arm,item in pin["arms"].items():
            t,xy,col,methods=arm_data(raw,number,arm)
            if list(methods)!=item["methods"]:
                raise ValueError("method changes")
            with np.load(locator(number,arm),allow_pickle=False) as v:
                tr,sign=v["tr"],v["sign"]
            inp=fingerprint(t,xy,col) if item["oracle_links"] else fingerprint(t,xy)
            if inp!=item["input"] or fingerprint(tr,sign)!=item["output"]:
                raise ValueError("hash mismatch")
            if not np.array_equal(tr,col) and item["oracle_links"]:
                raise ValueError("incorrect linked control")
            result[arm]=measure(labels,count,t,col,tr,sign,methods)
            print(fold,number,arm,"counted",flush=True)
        out[str(number)]=result
        del raw,labels
        gc.collect()
    write(store()/f"{fold}-counts.json",out)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("fold",choices=["dev","test"])
    run(ap.parse_args().fold)
