"""Use the existing offline reader. The movie and poster contain no source footage."""
import argparse, json, subprocess
from config_dw import OUT, write, store
from render import inspect, verify_video, check, STORY


def encode(folder,video):
    video.with_suffix('.png').write_bytes((folder/'1600-0-0.png').read_bytes())
    cmd=['ffmpeg','-nostdin','-y','-loglevel','error','-f','image2pipe','-framerate','10',
         '-vcodec','png','-i','pipe:0','-vf','fps=30','-an','-map_metadata','-1',
         '-c:v','libx264','-threads','4','-preset','fast','-crf','15','-pix_fmt','yuv420p',
         '-movflags','+faststart',str(video)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for i,j,seconds in STORY:
            frame=(folder/f'1600-{i}-{j}.png').read_bytes()
            for k in range(seconds*10):
                if i==0:
                    frame=(folder/f'anim-{j}-{min(k,95)}.png').read_bytes()
                proc.stdin.write(frame)
        proc.stdin.close()
        check(proc.wait()==0,'encode')


def run(target,ident,html):
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['render','check','decode','preview'])
    mode=p.parse_args().mode
    page=target/'index.html'
    video=target/(ident+'.mp4')
    if mode=='decode':
        verify_video(video)
        return
    folder=store()/'screen'
    create=mode=='render'
    if create or mode=='preview':
        page.write_text(html(),encoding='utf-8',newline='\n')
    check(page.read_text('utf8')==html(),'generated html')
    meta=inspect(page,folder,create)
    if mode=='preview':
        return
    if create:
        encode(folder,video)
    meta['video']=verify_video(video)
    if create:
        write(target/'screen.json',meta)
    else:
        check(json.loads(json.dumps(meta))==json.loads((target/'screen.json').read_bytes()),'metadata')


if __name__=='__main__':
    from exhibit_dw import html
    run(OUT,'DW01',html)
