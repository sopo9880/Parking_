"""Download a prespecified annotated public subset, independent of field counts."""
import argparse
from pathlib import Path
import zipfile
from public_kitti import HttpRanges,URL

def acquire(out,start=100,stop=124):
    out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(HttpRanges(URL)) as archive:
        for number in range(start,stop):
            name=f"{number:06}.png"
            (out/name).write_bytes(archive.read(f"training/image_2/{name}"))
    print(f"KITTI {len(list(out.glob('*.png')))} frames",flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--train",action="store_true")
    args=parser.parse_args()
    acquire(args.out,200,240) if args.train else acquire(args.out)
