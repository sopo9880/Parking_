"""Sparse local source decoding using the archived capture PTS and rectification."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import sys

import cv2 as cv
import numpy as np

BASE=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(BASE/"study-partial-count"))
from native import SIZE,projection


def decode(video,monitor,cache,times,output,archive_log):
    text=archive_log.read_text(errors="replace")
    stamps=[(int(n),int(p),float(t)) for n,p,t in
            re.findall(r"n:\s*(\d+) pts:\s*(-?\d+) pts_time:([0-9.eE+-]+)",text)]
    if [n for n,_,_ in stamps]!=list(range(len(cache.index))) or "time_base: 1/600" not in text:
        raise ValueError("The prior FFmpeg log does not cover the sealed archive grid")
    expected={tick:(p,t) for tick,(_,p,t) in zip(cache.rows,stamps,strict=True)}
    tolerance=max(t-expected[t][1] for t in times)
    if tolerance>.04 or any(expected[t][1]>t+1e-6 for t in times):
        raise ValueError("Source PTS exceeds archive tolerance")
    info=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
        "-show_entries","stream=width,height,avg_frame_rate,time_base","-of","json",str(video)]))["streams"][0]
    width,height=info["width"],info["height"]
    if info["time_base"]!="1/600":
        raise ValueError("Source uses an unexpected time base")
    transforms=projection(json.loads(monitor.read_bytes())["monitor_grid"]["grid_xy"],width,height)
    file=output/"panels-local.npy"
    panels=np.lib.format.open_memmap(file,mode="w+",dtype=np.uint8,shape=(len(times),3,SIZE[1],SIZE[0],3))
    chunks=[]
    for tick in times:
        if not chunks or tick-chunks[-1][-1]>2.5 or tick-chunks[-1][0]>10:
            chunks.append([])
        chunks[-1].append(tick)
    print(f"Decoding {len(times)} same-time frames across {len(chunks)} sparse local windows",flush=True)
    keys={t:i for i,t in enumerate(times)}
    def decode_window(entry):
        number,chunk=entry
        error=0.
        expr="+".join(f"eq(pts,{expected[t][0]})" for t in chunk)
        vf=output/f"filter-{number}-local.txt"
        vf.write_text(f"select='{expr}',hwdownload,format=p010le,showinfo,format=bgr24",encoding="ascii")
        seek=max(0,int(chunk[0])-1)
        command=["ffmpeg","-nostdin","-v","info","-copyts","-ss",str(seek),
            "-hwaccel","cuda","-hwaccel_output_format","cuda","-i",str(video),"-an",
            "-filter_threads","2","-/vf",str(vf),"-fps_mode","passthrough",
            "-frames:v",str(len(chunk)),"-f","rawvideo","-pix_fmt","bgr24","pipe:1"]
        logfile=output/f"decode-{number}-local.log"
        with logfile.open("wb") as log, subprocess.Popen(command,stdout=subprocess.PIPE,stderr=log) as process:
            try:
                for tick in chunk:
                    raw=process.stdout.read(width*height*3)
                    if len(raw)!=width*height*3:
                        raise OSError(f"Incomplete native stream in window {number}; inspect local FFmpeg log")
                    image=np.frombuffer(raw,np.uint8).reshape(height,width,3)
                    index=keys[tick]
                    for k,matrix in enumerate(transforms):
                        panels[index,k]=panel=cv.warpPerspective(image,matrix,SIZE)
                        derived=cv.cvtColor(cv.resize(panel,(216,122),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
                        old=cache.gray[cache.index[tick],k]
                        error=max(error,float(np.abs(derived.astype(np.int16)-old).mean()))
                        if error>.05:
                            raise ValueError(f"Decoded pixels do not match cached rectification: {tick}s, {error}")
                if process.wait():
                    raise OSError("FFmpeg failed with an incomplete source")
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        logged=[int(p) for p in re.findall(r"pts:\s*(-?\d+) pts_time:",logfile.read_text(errors="replace"))]
        if logged!=[expected[t][0] for t in chunk]:
            raise ValueError("Decoded FFmpeg PTS differ from the sealed cache sample")
        return error

    with ThreadPoolExecutor(max_workers=8) as pool:
        error=max(pool.map(decode_window,enumerate(chunks)))
    panels.flush()
    return panels,keys,{"source_resolution":[width,height],"source_fps":info["avg_frame_rate"],
                        "panel_resolution":list(SIZE),"raw_frames":len(times),"panels":3*len(times),
                        "decode_windows":len(chunks),"maximum_archive_gray_mae":error,"max_pts_age_s":tolerance}


def native_archive(directory,cache,times,output):
    """Reuse source-direct, separately archived colour panels at their exact cached times."""
    panels=np.lib.format.open_memmap(output/"panels-local.npy",mode="w+",dtype=np.uint8,
                                    shape=(len(times),3,SIZE[1],SIZE[0],3))
    from cases import CAMS
    error=0.
    for i,t in enumerate(times):
        for c,cam in enumerate(CAMS):
            source=directory/f"{cam}-{round(t*2):04d}.png"
            image=cv.imread(str(source))
            if image is None or image.shape!=(SIZE[1],SIZE[0],3):
                raise ValueError("Incomplete archive of native source colour panels")
            panels[i,c]=image
            derived=cv.cvtColor(cv.resize(image,(216,122),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
            previous=cache.gray[cache.index[t],c]
            error=max(error,float(np.abs(derived.astype(np.int16)-previous).mean()))
            if error>.05:
                raise ValueError("Saved colour pixels do not match the gray archive")
    panels.flush()
    return panels,{t:i for i,t in enumerate(times)},{"panel_resolution":list(SIZE),"raw_frames":len(times),
        "panels":len(times)*3,"maximum_archive_gray_mae":error,"capture_kind":"verified_source_colour_archive"}


def verified_partial(directory,cache,times,archive_log):
    text=archive_log.read_text(errors="replace")
    expected=[int(p) for p in re.findall(r"pts:\s*(-?\d+) pts_time:",text)]
    if len(expected)!=len(cache.rows):
        raise ValueError("Invalid original archive PTS registry")
    emitted=set()
    for log in directory.glob("decode-*-local.log"):
        emitted.update(int(p) for p in re.findall(r"pts:\s*(-?\d+) pts_time:",log.read_text(errors="replace")))
    array=np.load(directory/"panels-local.npy",mmap_mode="r")
    if len(array)!=len(times):
        raise ValueError("Partial source panel registry differs")
    error=0.
    found={}
    for i,t in enumerate(times):
        j=cache.index[t]
        if expected[j] not in emitted:
            continue
        errors=[]
        for c,im in enumerate(array[i]):
            old=cache.gray[j,c]
            made=cv.cvtColor(cv.resize(im,(216,122),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
            errors.append(float(np.abs(old.astype(np.int16)-made).mean()))
        if max(errors)<=.05:
            found[t]=i
            error=max(error,max(errors))
    return array,found,{"panel_resolution":list(SIZE),"raw_frames":len(found),"panels":len(found)*3,
        "requested_raw_frames":len(times),"maximum_archive_gray_mae":error,
        "capture_kind":"verified_partial_original_decode"}
