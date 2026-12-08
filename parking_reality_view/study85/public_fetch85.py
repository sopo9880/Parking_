"""Fetch a predetermined KITTI stereo tracking subset using byte-range ZIP reads."""
import argparse
import concurrent.futures
from pathlib import Path
import zipfile

from public_kitti import HttpRanges

BASE="https://s3.eu-central-1.amazonaws.com/avg-kitti/"
SEQ={(0,tuple(range(10,82,6))),(1,tuple(range(18,90,6))),(5,tuple(range(14,86,6)))}


def side(directory,cam):
    folder=directory/f"image_{cam}"
    folder.mkdir(exist_ok=True)
    url=BASE+f"data_tracking_image_{cam}.zip"
    with zipfile.ZipFile(HttpRanges(url)) as remote:
        for seq,ticks in sorted(SEQ):
            for t in ticks:
                member=f"training/image_{cam:02}/{seq:04}/{t:06}.png"
                dest=folder/f"{seq:04}-{t:06}.png"
                if not dest.is_file():
                    dest.write_bytes(remote.read(member))
            print(f"public stereo camera {cam} seq {seq:04}: {len(ticks)} frames",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    a=p.parse_args()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(side,a.directory,c) for c in (2,3)]
        for f in futures:
            f.result()
