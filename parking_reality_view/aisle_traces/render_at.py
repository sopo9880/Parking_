"""Use the verified MS01 runner and keyboard/viewport checks on the AT01 exhibit."""
import argparse,json,subprocess
from config_at import OUT as REPORT,write,store
from render import inspect,verify_video,check,STORY,SIZES,SEC
from exhibit_at import html


def encode(folder):
    video=REPORT/"AT01.mp4"
    (REPORT/"AT01.png").write_bytes((folder/"1600-0-0.png").read_bytes())
    cmd=["ffmpeg","-nostdin","-y","-loglevel","error","-f","image2pipe","-framerate","10",
         "-vcodec","png","-i","pipe:0","-vf","fps=30","-an","-map_metadata","-1",
         "-c:v","libx264","-threads","4","-preset","fast","-crf","15","-pix_fmt","yuv420p",
         "-movflags","+faststart",str(video)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for i,j,seconds in STORY:
            frame=(folder/f"1600-{i}-{j}.png").read_bytes()
            for k in range(seconds*10):
                if i==0:
                    frame=(folder/f"anim-{j}-{min(k,95)}.png").read_bytes()
                proc.stdin.write(frame)
        proc.stdin.close()
        check(proc.wait()==0,"encode")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=["render","check","decode"])
    mode=ap.parse_args().action
    path=REPORT/"index.html"
    video=REPORT/"AT01.mp4"
    if mode=="decode":
        verify_video(video)
    else:
        make=mode=="render"
        if make:
            path.write_text(html(),encoding="utf-8",newline="\n")
        check(path.read_text(encoding="utf-8")==html(),"different HTML")
        folder=store()/"screen"
        meta=inspect(path,folder,make)
        if make:
            encode(folder)
        meta["video"]=verify_video(video)
        if make:
            write(REPORT/"screen.json",meta)
        else:
            check(json.loads(json.dumps(meta))==json.loads((REPORT/"screen.json").read_bytes()),"metadata")
