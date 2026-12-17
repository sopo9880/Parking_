"""Download only CC0 DLP numerical annotations; no images, executables or telemetry."""
import argparse, datetime as dt, hashlib, json, os, shutil, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent / "reports" / "motion-sign"
API = "https://zenodo.org/api/records/10084683"
DOI = "10.5061/dryad.tht76hf5b"
SCENES = range(1,31)


def store():
    p = Path(os.environ["MS_STORE"]).resolve()
    if p.is_relative_to(HERE.parents[1]):
        raise ValueError("Use a local folder outside the repository")
    p.mkdir(exist_ok=True, parents=True)
    return p


def write(path, doc):
    path.write_text(json.dumps(doc,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n",
                    encoding="utf-8",newline="\n")


def read(path):
    return json.loads(path.read_bytes())


def digest(path,kind="sha256"):
    with path.open("rb") as src:
        return hashlib.file_digest(src,kind).hexdigest()


def name(i,which):
    return f"DJI_{i:04}_{which}.json"


def loadrec():
    import requests
    r=requests.get(API,timeout=(10,50))
    r.raise_for_status()
    j=r.json()
    if j["doi"]!=DOI or j["metadata"]["license"]["id"]!="cc-zero":
        raise ValueError("source metadata changed")
    return {s["key"]:s for s in j["files"]}


def pull(args):
    import requests
    s,i,k=args
    key=name(i,k)
    url=API+"/files/"+key+"/content"
    if s["links"]["self"]!=url or not s["checksum"].startswith("md5:"):
        raise ValueError(key)
    def valid(p):
        return p.is_file() and p.stat().st_size==s["size"] and digest(p,"md5")==s["checksum"][4:]
    folder=store()/"annotations"
    folder.mkdir(exist_ok=True)
    file=folder/key
    if file.exists() and not valid(file):
        raise ValueError("bad existing file: "+key)
    if not file.exists():
        partial=file.with_suffix(".part")
        cache=os.environ.get("DLP_EXISTING")
        if cache and valid(Path(cache)/key):
            shutil.copyfile(Path(cache)/key,partial)
        else:
            for attempt in range(5):
                try:
                    with requests.get(url,stream=True,timeout=(20,90)) as r, partial.open("wb") as dst:
                        r.raise_for_status()
                        for chunk in r.iter_content(1024*1024):
                            dst.write(chunk)
                    if valid(partial):
                        break
                    raise IOError("checksum: "+key)
                except (requests.RequestException,IOError) as err:
                    if attempt==4:
                        raise
                    print("retry",key,attempt,type(err).__name__,flush=True)
                    time.sleep(3*(2**attempt))
        if not valid(partial):
            raise ValueError("checksum "+key)
        partial.replace(file)
    item=dict(file=key,bytes=s["size"],md5=s["checksum"][4:],sha256=digest(file))
    if k=="scene":
        item["date"]=str(dt.datetime.fromisoformat(read(file)["timestamp"]).date())
    print(key,item.get("date",""),item["bytes"],flush=True)
    return item


def get(manifest,ids,workers):
    meta=loadrec()
    jobs=[(meta[name(i,k)],i,k) for i in ids for k in
          (["scene"] if manifest else ["scene","agents","frames","instances","obstacles"])]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(pull,jobs))
    out=dict(doi=DOI,source=API,license="CC0-1.0",files=rows,bytes=sum(b["bytes"] for b in rows))
    target=store()/("dates.json" if manifest else "inputs.json")
    write(target,out)
    if (REPORT/target.name).exists() and out!=read(REPORT/target.name):
        raise ValueError("different input manifest")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--dates-only",action="store_true")
    ap.add_argument("--scenes",type=int,nargs="+",default=list(SCENES),choices=SCENES)
    ap.add_argument("--workers",type=int,default=2,choices=[1,2,3])
    args=ap.parse_args()
    get(args.dates_only,args.scenes,args.workers)
