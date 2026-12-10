"""Loopback-only review app. Sensitive evidence stays in the local data directory."""
import argparse
from contextlib import closing
import csv
from datetime import datetime, timezone
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import os
import re
import shutil
import sqlite3
import subprocess
from threading import Lock,Thread
from urllib.parse import urlsplit,parse_qs
from urllib.request import urlopen
import webbrowser

from inventory import HERE,CAMS,read,sha,scan,coords
from review_plan import ReviewPlan

QUESTIONS=read(HERE/"questions.json")
STATIC={"/":("index.html","text/html"),"/app.js":("app.js","text/javascript"),"/style.css":("style.css","text/css")}
JSON="application/json; charset=utf-8"
CSV_FIELDS=("case_id","status","video_hash","video_hash_role","video_time","cameras","questions","answer",
            "confidence","note","viewed_original_segments","completed_at","saved_at","research_refs","target_references","revision_history","cohort","answer_source","review_resolution","related_event_case_id")


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self,out,catalog,cache,original,root=None):
        self.output=out
        self.catalog=catalog
        self.cases={c["id"]:c for c in catalog["cases"]}
        self.db_path=out/"answers.sqlite"
        self.media={c:out/"media"/(c+".mp4") for c in CAMS}
        self.media={k:v for k,v in self.media.items() if v.is_file() and v.stat().st_size}
        if original and (original.suffix.lower()==".mov" or (original.is_file() and original.stat().st_size)):
            self.media["original"]=original
        provenance=out/"media-hashes.json"
        previous=read(provenance) if provenance.is_file() else {}
        self.hashes={}
        for k,path in self.media.items():
            if k=="original" and path.suffix.lower()==".mov":
                self.hashes[k]={"fingerprint":[str(path)],"sha256":None}
                continue
            stat=path.stat()
            key=[str(path),stat.st_size,stat.st_mtime_ns]
            cached=previous.get(k,{})
            full_hash=cached.get("sha256") if cached.get("fingerprint")==key else None
            if full_hash is None and not (k=="original" and path.suffix.lower()==".mov"):
                full_hash=sha(path)
            self.hashes[k]={"fingerprint":key,"sha256":full_hash}
        provenance.write_text(json.dumps(self.hashes,ensure_ascii=False,indent=2),encoding="utf-8")
        self.primary_hash=next((rec["sha256"] for key,rec in self.hashes.items() if key=="original"),None)
        self.original_segmented="original" in self.media and self.media["original"].suffix.lower()==".mov"
        self.segment_jobs={}
        self.raw_hashes={}
        self.segment_lock=Lock()
        self.segment_dir=out/"media"/"raw-segments"
        self.segment_dir.mkdir(parents=True,exist_ok=True)
        self.reference={}
        history=Path(os.environ.get("USERPROFILE",Path.home()))/"OneDrive"/"Desktop"/"cctv_ground_truth_FINAL.csv"
        if history.is_file():
            with history.open(encoding="utf-8-sig",newline="") as f:
                for row in csv.DictReader(f):
                    from inventory import seconds
                    t=seconds(row.get("timestamp"))
                    if t is not None:
                        self.reference[t]={k:v for k,v in row.items() if "count" in k or k=="timestamp"}
        legacy=Path(os.environ.get("USERPROFILE",Path.home()))/"OneDrive"/"Desktop"/"parking_slot_engine"/"user_data"/"autonomous_research"
        self.plan=ReviewPlan(root or out.parent,legacy,self.cases,self.reference)
        self.detections={}
        if cache.is_file():
            for line in cache.read_text(encoding="utf-8").splitlines():
                t,panels=json.loads(line)
                self.detections[t]=panels
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS current(case_id TEXT PRIMARY KEY, payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY, case_id TEXT NOT NULL, payload TEXT NOT NULL);
            """)

    def raw_segment(self,start):
        if not self.original_segmented:
            return {"status":"ready","start":0,"end":1230,"url":"/media/original"}
        start=max(0,min(1215,int(start)//15*15))
        path=self.segment_dir/f"{start:04d}.mp4"
        if path.is_file() and path.stat().st_size:
            fingerprint=self.raw_hashes.get(start)
            if not fingerprint:
                fingerprint=sha(path)
                self.raw_hashes[start]=fingerprint
            return {"status":"ready","start":start,"end":min(1230,start+15),"url":f"/raw/{start:04d}",
                    "sha256":fingerprint}
        with self.segment_lock:
            previous=self.segment_jobs.get(start)
            if previous=="error":
                return {"status":"error","message":"원본 구간을 읽지 못했습니다. 보정 영상은 계속 확인할 수 있습니다."}
            # Defer newer requests until the local decoder is available.
            if previous!="working" and "working" not in self.segment_jobs.values():
                self.segment_jobs[start]="working"
                Thread(target=self._render_segment,args=(start,path),daemon=True).start()
        return {"status":"preparing","start":start}

    def _render_segment(self,start,path):
        temporary=path.with_suffix(".working.mp4")
        try:
            source=self.media["original"]
            subprocess.run(["ffmpeg","-nostdin","-v","error","-y","-ss",str(start),"-i",str(source),
                "-t","17","-an","-vf","scale=1280:-2","-c:v","libx264","-preset","ultrafast","-crf","22",
                "-pix_fmt","yuv420p","-movflags","+faststart",str(temporary)],
                check=True,timeout=210,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            if not temporary.stat().st_size:
                raise ValueError("Empty segment")
            temporary.replace(path)
            result="ready"
        except (OSError,ValueError,subprocess.SubprocessError):
            result="error"
        with self.segment_lock:
            self.segment_jobs[start]=result

    def connect(self):
        return sqlite3.connect(self.db_path,timeout=10)

    def answer(self,key):
        with closing(self.connect()) as db:
            row=db.execute("SELECT payload FROM current WHERE case_id=?",(key,)).fetchone()
        return json.loads(row[0]) if row else None

    def saved_answers(self):
        with closing(self.connect()) as db:
            return {k:json.loads(payload) for k,payload in db.execute("SELECT case_id,payload FROM current")
                    if k in self.cases}

    def write(self,key,body):
        status=body.get("status")
        if status not in ("draft","deferred","completed"):
            raise ValueError("저장 상태가 잘못됐습니다.")
        picked=body.get("answer",{})
        active=self.plan.visible(key,self.saved_answers(),body.get("mode")=="focus")
        if not isinstance(picked,dict) or any(k not in active or v not in QUESTIONS[k] for k,v in picked.items()):
            raise ValueError("지원하지 않는 질문 또는 응답입니다.")
        if status=="completed" and (not active or set(picked)!=set(active)):
            raise ValueError("표시된 질문의 답을 선택하세요. 판단 불가능도 응답입니다.")
        confidence=body.get("confidence","")
        if confidence not in ("","낮음","보통","높음"):
            raise ValueError("확신도가 잘못됐습니다.")
        note=body.get("note","")
        if not isinstance(note,str) or len(note)>4000:
            raise ValueError("메모는 4,000자까지 저장됩니다.")
        viewed=body.get("viewed_original_segments",[])
        if not isinstance(viewed,list) or any(not isinstance(n,int) or n not in self.raw_hashes for n in viewed):
            raise ValueError("검증한 원본 구간 참조가 잘못됐습니다.")
        checked=[{"start_s":n,"sha256":self.raw_hashes[n]} for n in sorted(set(viewed))]
        payload={"status":status,"answer":picked,"confidence":confidence,"note":note,
                 "viewed_original_segments":checked,"saved_at":utc(),
                 "completed_at":utc() if status=="completed" else None,"answer_source":"local_human_review_form"}
        # Autosaves after a submission stay staged until intentionally resubmitted.
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            old=db.execute("SELECT payload FROM current WHERE case_id=?",(key,)).fetchone()
            if old:
                previous=json.loads(old[0])
                old_answers=previous.get("staged",previous)["answer"]
                payload["answer"]={**{k:v for k,v in old_answers.items() if k not in active},**picked}
                old_material=previous.get("staged",previous).get("viewed_original_segments",[])
                material={x["start_s"]:x for x in old_material+checked}
                payload["viewed_original_segments"]=[material[n] for n in sorted(material)]
                if previous["status"]=="completed" and status=="draft":
                    payload={**previous,"staged":{**payload}}
                if all(previous.get(k)==payload.get(k) for k in ("status","answer","note","confidence","viewed_original_segments","staged")):
                    return previous
            encoded=json.dumps(payload,ensure_ascii=False)
            db.execute("INSERT OR REPLACE INTO current VALUES (?,?)",(key,encoded))
            if status!="draft":
                db.execute("INSERT INTO history(case_id,payload) VALUES (?,?)",(key,encoded))
        return payload

    def export(self):
        result=[]
        saved=self.saved_answers()
        with closing(self.connect()) as db:
            for key,value in db.execute("SELECT case_id,payload FROM current ORDER BY case_id"):
                case=self.cases.get(key)
                if not case:
                    continue
                payload=json.loads(value)
                payload.pop("staged",None)
                selected=[self.hashes[c]["sha256"] for c in case["cameras"] if c in self.hashes]
                if not selected:
                    selected=[self.hashes[c]["sha256"] for c in CAMS if c in self.hashes]
                result.append({"case_id":key,"video_hash":self.primary_hash or selected,
                    "video_hash_role":"source_or_uncorrected_browser_proxy" if self.primary_hash else "rectified_media",
                    "video_time":case["time"],"cameras":case["cameras"],"questions":self.plan.questions(key),**payload,
                    "research_refs":[{k:v for k,v in e.items() if k!="prior"} for e in case["links"]]+self.plan.refs.get(key,[]),
                    "review_resolution":self.plan.resolution(key,saved),"related_event_case_id":self.plan.related.get(key),
                    "target_references":case["targets"],"cohort":"reused_development_video",
                    "revision_history":[json.loads(r[0]) for r in db.execute(
                        "SELECT payload FROM history WHERE case_id=? ORDER BY id",(key,))]})
        return result


def handler(store):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass

        def _allowed(self):
            host=self.headers.get("Host","").lower()
            return bool(re.fullmatch(r"(?:127\.0\.0\.1|localhost):[0-9]+",host))

        def _send(self,status,body,content_type=JSON,name=None):
            self.send_response(status)
            self.send_header("Content-Type",content_type)
            self.send_header("Content-Length",str(len(body)))
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("Content-Security-Policy","default-src 'self'; style-src 'self'; media-src 'self'; connect-src 'self'; frame-ancestors 'none'")
            if name:
                self.send_header("Content-Disposition",f'attachment; filename="{name}"')
            self.end_headers()
            if self.command!="HEAD":
                self.wfile.write(body)

        def _json(self,value,status=200,name=None):
            data=json.dumps(value,ensure_ascii=False,separators=(",",":")).encode("utf-8")
            self._send(status,data,JSON,name)

        def _film(self,path):
            size=path.stat().st_size
            raw=self.headers.get("Range")
            start,end=0,size-1
            if raw:
                m=re.fullmatch(r"bytes=(\d*)-(\d*)",raw)
                if not m or not any(m.groups()):
                    self.send_error(416)
                    return
                if m[1]:
                    start=int(m[1])
                    end=min(size-1,int(m[2])) if m[2] else size-1
                else:
                    start=max(0,size-int(m[2]))
                if start>end:
                    self.send_response(416)
                    self.send_header("Content-Range",f"bytes */{size}")
                    self.send_header("Content-Length","0")
                    self.end_headers()
                    return
            self.send_response(206 if raw else 200)
            self.send_header("Content-Type","video/mp4")
            self.send_header("Accept-Ranges","bytes")
            self.send_header("Content-Length",str(end-start+1))
            if raw:
                self.send_header("Content-Range",f"bytes {start}-{end}/{size}")
            self.end_headers()
            if self.command=="HEAD":
                return
            with path.open("rb") as f:
                f.seek(start)
                remaining=end-start+1
                try:
                    while remaining:
                        chunk=f.read(min(512*1024,remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining-=len(chunk)
                except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):
                    pass

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            if not self._allowed():
                return self._json({"error":"loopback only"},403)
            path=urlsplit(self.path).path
            if path in STATIC:
                file,mime=STATIC[path]
                return self._send(200,(HERE/file).read_bytes(),mime+"; charset=utf-8")
            if path.startswith("/media/"):
                film=store.media.get(path.rsplit("/",1)[-1])
                return self._film(film) if film else self._json({"error":"영상 없음"},404)
            if path=="/api/raw-segment":
                if not store.original_segmented:
                    return self._json({"error":"구간 변환 입력 없음"},404)
                try:
                    t=float(parse_qs(urlsplit(self.path).query).get("time",["0"])[0])
                    if not 0<=t<=1230:
                        raise ValueError("원본 시각 범위 오류")
                    return self._json(store.raw_segment(t))
                except (ValueError,OverflowError):
                    return self._json({"error":"영상 시각을 확인하세요."},400)
            if re.fullmatch(r"/raw/\d{4}",path):
                film=store.segment_dir/(path.rsplit("/",1)[-1]+".mp4")
                return self._film(film) if film.is_file() else self._json({"error":"원본 구간 준비 중"},404)
            if path=="/api/ready":
                return self._json({"app":"parking-human-validation"})
            if path=="/api/index":
                saved=store.saved_answers()
                rows=[]
                for c in store.cases.values():
                    key=c["id"]
                    rows.append({**{k:c[k] for k in ("id","time","start","end","cameras","priority")},
                                 "questions":store.plan.questions(key),"classes":store.plan.classification(key,saved),
                                 "focus":store.plan.focus.get(key)})
                return self._json({"cases":rows,"statuses":{k:v["status"] for k,v in saved.items()},"questions":QUESTIONS,
                                   "plan":store.plan.counts(saved),"media":list(store.media),
                                   "segmented_original":store.original_segmented,"unplaced":len(store.catalog["unplaced"])})
            if path=="/api/plan.json":
                return self._json(store.plan.export(store.saved_answers()),name="parking-review-plan.json")
            if path=="/api/plan-summary":
                return self._json(store.plan.counts(store.saved_answers()))
            if path in ("/api/export.json","/api/export.csv"):
                rows=store.export()
                if path.endswith(".json"):
                    return self._json(rows,name="parking-validation.json")
                text=io.StringIO(newline="")
                writer=csv.DictWriter(text,fieldnames=CSV_FIELDS)
                writer.writeheader()
                for r in rows:
                    values={k:r.get(k) for k in CSV_FIELDS}
                    for k,v in values.items():
                        if isinstance(v,(list,dict)):
                            values[k]=json.dumps(v,ensure_ascii=False,separators=(",",":"))
                        elif isinstance(v,str) and v.startswith(("=","+","-","@","\t","\r")):
                            values[k]="'"+v
                    writer.writerow(values)
                return self._send(200,text.getvalue().encode("utf-8-sig"),"text/csv; charset=utf-8","parking-validation.csv")
            if path=="/api/inventory.json":
                # Count-only download is deliberately free of hidden labels.
                return self._json({k:v for k,v in store.catalog.items() if k not in ("cases","unplaced")},name="inventory.json")
            parts=path.strip("/").split("/")
            if len(parts)==3 and parts[0]=="api" and parts[2] in store.cases:
                _,route,key=parts
                case=store.cases[key]
                if route=="case":
                    fields=("id","time","start","end","cameras","targets","segments","region_asset")
                    saved=store.saved_answers()
                    focus=parse_qs(urlsplit(self.path).query).get("mode")==["focus"]
                    info=store.plan.focus.get(key)
                    return self._json({**{k:case[k] for k in fields if k in case},"answer":saved.get(key),
                                       "questions":store.plan.visible(key,saved,focus),
                                       "classes":store.plan.classification(key,saved),"focus":info,
                                       "question_aliases":{q:store.plan.aliases[key,q] for q in store.plan.questions(key) if (key,q) in store.plan.aliases}})
                if route=="prior":
                    value=store.answer(key)
                    if not value or value["status"]!="completed":
                        return self._json({"error":"답변을 제출한 후 비교할 수 있습니다."},403)
                    prior=list(case["links"])
                    prior.extend(store.plan.refs.get(key,[]))
                    resolution=store.plan.resolution(key,store.saved_answers())
                    if resolution:
                        prior.append({"study":"검증 계획 근거","resolution":resolution})
                    exact=store.reference.get(case["time"])
                    if exact:
                        prior.append({"study":"역사 수량 정답 · 같은 기록 시각의 개발 비교용","prior":exact})
                    return self._json(prior)
                if route=="boxes":
                    lo=round(case["start"]*10)
                    hi=round(case["end"]*10)
                    rows={t:[[coords(x,(864,486)) for x in pane] for pane in store.detections[t]]
                          for t in range(lo+lo%2,hi+1,2) if t in store.detections}
                    return self._json(rows)
            return self._json({"error":"요청한 자료가 없습니다."},404)

        def do_POST(self):
            if not self._allowed() or self.headers.get("Origin")!="http://"+self.headers["Host"]:
                return self._json({"error":"로컬 페이지에서만 저장할 수 있습니다."},403)
            p=urlsplit(self.path).path
            key=p.rsplit("/",1)[-1]
            if not p.startswith("/api/answer/") or key not in store.cases:
                return self._json({"error":"등록된 사례가 아닙니다."},404)
            try:
                n=int(self.headers.get("Content-Length","0"))
                if not 0<n<=25000:
                    raise ValueError("요청 크기가 잘못됐습니다.")
                return self._json(store.write(key,json.loads(self.rfile.read(n))))
            except (ValueError,TypeError,AttributeError) as exc:
                return self._json({"error":str(exc)},400)
    return Handler


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(os.environ.get("LOCALAPPDATA",Path.home())))
    p.add_argument("--data",type=Path)
    p.add_argument("--original",type=Path)
    p.add_argument("--port",type=int,default=8774)
    p.add_argument("--rebuild",action="store_true")
    p.add_argument("--no-browser",action="store_true")
    a=p.parse_args()
    out=a.data or a.root/"ParkingHumanValidation"
    if a.rebuild or not (out/"catalog.json").is_file():
        scan(a.root,out)
    original=a.original
    if original is None:
        proxy=out/"media"/"original.mp4"
        cfg=out/"original-path.txt"
        original=proxy if proxy.is_file() else Path(cfg.read_text(encoding="utf-8-sig").strip()) if cfg.is_file() else None
    store=Store(out,read(out/"catalog.json"),a.root/"ParkingMovingCount"/"aisle"/"detections.jsonl",original,a.root)
    try:
        server=ThreadingHTTPServer(("127.0.0.1",a.port),handler(store))
    except OSError:
        if a.rebuild or a.no_browser or a.data or a.root!=Path(os.environ.get("LOCALAPPDATA",Path.home())):
            raise
        url=f"http://127.0.0.1:{a.port}/"
        with urlopen(url+"api/ready",timeout=2) as response:
            if json.load(response).get("app")!="parking-human-validation":
                raise RuntimeError("The port is used by a different program.")
        webbrowser.open(url)
        return
    url=f"http://127.0.0.1:{server.server_port}/"
    print(f"{url}  |  {len(store.cases)} cases  |  {out}",flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__=="__main__":
    main()
