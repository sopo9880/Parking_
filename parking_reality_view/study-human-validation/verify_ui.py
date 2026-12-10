"""Browser and persistence smoke test against real local footage in an isolated workspace."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request,urlopen

from playwright.sync_api import sync_playwright

HERE=Path(__file__).resolve().parent


def wait(read,timeout=30):
    until=time.monotonic()+timeout
    while time.monotonic()<until:
        try:
            if val:=read():
                return val
        except (OSError,RuntimeError):
            pass
        time.sleep(.12)
    raise AssertionError("Timed out waiting for browser or server")


def read_json(url):
    with urlopen(url,timeout=3) as p:
        return json.load(p)


@contextmanager
def serve(root,data,python):
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port=s.getsockname()[1]
    proc=subprocess.Popen([str(python),str(HERE/"server.py"),"--root",str(root),"--data",str(data),
                           "--no-browser","--port",str(port)],stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
    url=f"http://127.0.0.1:{port}"
    try:
        wait(lambda:read_json(url+"/api/index"))
        yield url
    finally:
        proc.terminate();proc.wait(timeout=12)


def link(src,dst):
    if not dst.exists():
        try:
            os.link(src,dst)
        except OSError:
            shutil.copyfile(src,dst)


def main(a):
    a.sandbox.mkdir(parents=True,exist_ok=True)
    if (a.sandbox/"answers.sqlite").exists():
        raise ValueError("Use a fresh isolated test directory")
    (a.sandbox/"media"/"raw-segments").mkdir(parents=True,exist_ok=True)
    link(a.live/"catalog.json",a.sandbox/"catalog.json")
    for key in ("top_left","bottom_left","bottom_right","original"):
        f=a.live/"media"/(key+".mp4")
        if f.is_file():
            link(f,a.sandbox/"media"/f.name)
    path=a.live/"original-path.txt"
    if path.is_file():
        link(path,a.sandbox/path.name)
    for f in (a.live/"media"/"raw-segments").glob("[0-9][0-9][0-9][0-9].mp4"):
        link(f,a.sandbox/"media"/"raw-segments"/f.name)
    catalog=json.loads((a.live/"catalog.json").read_bytes())
    selected=next(c for c in catalog["cases"] if any(m.get("track") for m in c["targets"])
                  and c["time"]<1230)
    early=min(catalog["cases"],key=lambda x:x["time"])
    result={}
    with sync_playwright() as app:
        browser=app.chromium.launch(executable_path=str(a.browser),headless=True,args=["--disable-background-networking"])
        page=browser.new_page()
        with serve(a.root,a.sandbox,a.python) as url:
            page.goto(url)
            page.locator("video").first.wait_for()
            wait(lambda:page.locator("video").count()==3 and page.evaluate(
                "() => [...document.querySelectorAll('video')].every(x=>x.readyState>=2)"))
            page.locator("#jump").click()
            page.locator("#play").click()
            current=page.locator("video").first.evaluate("v=>v.currentTime")
            wait(lambda:page.locator("video").first.evaluate("v=>v.currentTime")>current+.2)
            page.locator("#play").click()
            page.locator("#forward").click()
            result["three_rectified_streams_played"]=True
            with urlopen(Request(url+"/media/top_left",headers={"Range":"bytes=0-31"}),timeout=5) as sample:
                assert sample.status==206 and len(sample.read())==32
            original_available="original" in read_json(url+"/api/index")["media"]
            page.evaluate("localStorage.setItem('rvWorkset','archive')")
            if original_available:
                page.evaluate("(id)=>{localStorage.setItem('rvWorkset','archive');localStorage.setItem('rvCurrent',id)}",early["id"])
                page.reload();page.locator("#title").get_by_text(early["id"],exact=False).wait_for()
                page.locator("#mode").click()
                wait(lambda:page.locator("#mode").get_attribute("aria-pressed")=="true" and
                     page.locator("video").count()==1 and page.locator("video").first.evaluate("v=>v.readyState>=2"),60)
                page.locator("#play").click()
                t=page.locator("video").first.evaluate("v=>v.currentTime")
                wait(lambda:page.locator("video").first.evaluate("v=>v.currentTime")>t+.15)
                result["uncorrected_stream_played"]=True
            page.evaluate("(id)=>{localStorage.setItem('rvWorkset','archive');localStorage.setItem('rvCurrent',id)}",selected["id"])
            page.reload()
            page.locator("#title").get_by_text(selected["id"],exact=False).wait_for()
            assert page.locator("#compare").is_hidden()
            try:
                read_json(url+"/api/prior/"+selected["id"])
                raise AssertionError("Blind comparison leaked")
            except HTTPError as err:
                assert err.code==403
            page.locator("#boxes").check()
            assert page.locator("#boxes").is_checked()
            page.locator("#paths").check()
            wait(lambda:page.evaluate("""() => [...document.querySelectorAll('canvas')].some(c=>c.getContext('2d').getImageData(0,0,c.width,c.height).data.some((v,i)=>i%4===3&&v>0))"""))
            result["actual_path_overlays_rendered"]=True
            page.locator("#defer").click()
            wait(lambda:(read_json(url+"/api/case/"+selected["id"]).get("answer") or {}).get("status")=="deferred")
            result["deferral_persisted"]=True
            for fields in page.locator("fieldset").all():
                fields.get_by_text("판단 불가능",exact=True).click()
            page.locator("#note").fill("로컬 브라우저 검증")
            page.locator("#confidence").select_option("보통")
            wait(lambda:(read_json(url+"/api/case/"+selected["id"]).get("answer") or {}).get("status")=="draft")
            result["autosave_draft"]=True
            page.locator("#submit").click()
            page.locator("#compare").wait_for()
            page.locator("#compare").click()
            wait(lambda:bool(page.locator("#prior").inner_text()))
            assert read_json(url+"/api/prior/"+selected["id"])
            entry=next(x for x in read_json(url+"/api/export.json") if x["case_id"]==selected["id"])
            assert all(v=="판단 불가능" for v in entry["answer"].values())
            assert entry["status"]=="completed" and len(entry["revision_history"])==2
            assert entry["video_hash"]
            with urlopen(url+"/api/export.csv",timeout=5) as response:
                assert selected["id"] in response.read().decode("utf-8-sig")
            result["blind_gate_and_exports"]=True
        with serve(a.root,a.sandbox,a.python) as url:
            old=read_json(url+"/api/case/"+selected["id"])["answer"]
            assert old["note"]=="로컬 브라우저 검증" and old["status"]=="completed"
            page.goto(url)
            page.locator("video").first.wait_for()
            page.evaluate("(id)=>{localStorage.setItem('rvWorkset','archive');localStorage.setItem('rvCurrent',id)}",selected["id"])
            page.reload()
            page.locator("#title").get_by_text(selected["id"],exact=False).wait_for()
            page.locator("#note").fill("로컬 판정 수정")
            page.locator("#submit").click()
            wait(lambda:any(x["case_id"]==selected["id"] and x["note"]=="로컬 판정 수정" and
                 len(x["revision_history"])==3 for x in read_json(url+"/api/export.json")))
            result["revision_history"]=True
            # Restart leaves the submitted record independent of the browser origin.
            result["resumed_after_server_restart"]=True
            old_record=next(x for x in read_json(url+"/api/export.json") if x["case_id"]==selected["id"])
            idx=read_json(url+"/api/index")
            focus=[c for c in idx["cases"] if c["focus"]]
            assert len(focus)==17 and len(idx["cases"])==len(catalog["cases"])
            assert idx["plan"]["archive_human_question_links"]>0 and idx["plan"]["duplicate_question_links"]>0
            assert idx["plan"]["historical_count_samples"]==124
            result["prior_human_archive_and_catalog_preserved"]=True
            page.locator("#workset").select_option("focus")
            page.locator("#continuous").click()
            page.locator("video").first.wait_for()
            wait(lambda:page.locator("video").first.evaluate("v=>!v.paused && v.currentTime>0"))
            page.locator("#scrub").evaluate("(el,t)=>{el.value=t;el.dispatchEvent(new Event('input'));}",focus[0]["focus"]["start"])
            page.locator("#title").get_by_text(focus[0]["id"],exact=False).wait_for()
            assert page.locator("video").first.evaluate("v=>!v.paused")
            assert page.locator("fieldset").count()==5
            assert page.locator("input[name=facility]").count()==0
            assert page.locator("#compare").is_hidden()
            for fields in page.locator("fieldset").all():
                fields.get_by_text("판단 불가능",exact=True).click()
            page.locator("#submit").click()
            wait(lambda:read_json(url+"/api/plan-summary")["questions"]["required"]==80)
            assert page.locator("video").first.evaluate("v=>!v.paused")
            plan=read_json(url+"/api/plan.json")
            event=next(x for x in plan["items"] if x["case_id"]==focus[0]["id"])
            assert event["shared_event_research_refs"] and event["resolution"]["facility"]["origin"]=="video_scope_limit"
            latest=read_json(url+"/api/export.json")
            assert len(latest)==2
            preserved=next(x for x in latest if x["case_id"]==selected["id"])
            assert preserved["revision_history"]==old_record["revision_history"]
            result["continuous_focus_questions_and_linkage"]=True
        browser.close()
    (a.sandbox/"test-results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("root","live","sandbox","browser","python"):
        parser.add_argument(key,type=Path)
    main(parser.parse_args())
