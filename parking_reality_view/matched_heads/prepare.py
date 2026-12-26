"""Causal source recovery. Only raw images, automated panel grid and PTS are read."""
import hashlib
import importlib.util
import re
import subprocess as sp
from time import perf_counter
from lab import (HOME, LAB, ROOT, STORE, HW, N, NAMES, MP_HASH, vm, cv, np, fixed,
                 read, write, sha, panel_cache, logged_pairs, media_files)

SRC_SHA = 'c2efd091392ae0ff0b50164741094a23448ec05f376502da8cb965ec95be0456'
GRID_SHA = '2159f9f8337ee127faa4dedeff672311bce540b838d31cc40d30b1e5d1db8cc9'
PTS_SHA = '99768fe7d43748c8f75bc2dbe23755c4220a1c9200589f25d90d78705aa56b4e'


def expr(ids):
    if len(ids)==1:
        return f'eq(n,{ids[0]})'
    m = len(ids)//2
    return '('+expr(ids[:m])+'+'+expr(ids[m:])+')'


def grid():
    spec = importlib.util.spec_from_file_location('auto_panels', ROOT/'study-partial-count/native.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    pts = np.load(fixed(HOME/'ParkingClockGeometry/pts-local.npy', PTS_SHA))
    assert len(pts)==36920 and np.all(np.diff(pts)>0)
    ids = np.searchsorted(pts, np.arange(N)/2+1e-8, side='right')-1
    ages = np.arange(N)/2-pts[ids]
    assert np.all(np.diff(ids)>0) and ids[0]>=0 and ages.min()>=-1e-8 and ages.max()<.05
    p = fixed(HOME/'ParkingRealityView77/study77-original/metrics.json', GRID_SHA)
    mats = m.projection(read(p)['monitor_grid']['grid_xy'], 1920, 1080)
    assert len(mats)==3 and m.SIZE==HW[::-1] and tuple(m.CAMS)==NAMES
    return pts, ids, mats


def recover(pts, ids, mats):
    from pathlib import Path
    t = (HOME/'ParkingMovingCount/aisle/ffmpeg.log').open(encoding='utf8').read(4000)
    src = fixed(Path(re.search(r"from '(.+?)':",t)[1]), SRC_SHA)
    schedule, log = LAB/'filter.txt', LAB/'decode.log'
    schedule.write_text(f"select='{expr(ids)}',hwdownload,format=p010le,showinfo,format=bgr24",
                        encoding='ascii')
    cmd = ['ffmpeg','-nostdin','-v','info','-hwaccel','cuda','-hwaccel_output_format','cuda',
           '-i',str(src),'-map','0:v:0','-an','-sn','-dn','-/vf',str(schedule),
           '-fps_mode','passthrough','-f','rawvideo','-pix_fmt','bgr24','pipe:1']
    temp = LAB/'raw.bgr.writing'
    with log.open('wb') as err, temp.open('wb') as dest, sp.Popen(cmd,stdout=sp.PIPE,stderr=err) as p:
        try:
            for j in range(N):
                b = p.stdout.read(1920*1080*3)
                assert len(b)==1920*1080*3, 'source decode'
                frm = np.frombuffer(b,np.uint8).reshape(1080,1920,3)
                for h in mats:
                    dest.write(cv.warpPerspective(frm,h,HW[::-1]))
                if j%500==0:
                    print('decoded',j,flush=True)
            assert not p.stdout.read(1) and p.wait()==0
        finally:
            if p.poll() is None:
                p.kill()
    text = log.read_text('utf8',errors='replace')
    a,b = map(int,re.search(r'config in time_base:\s*(\d+)/(\d+)',text).groups())
    entries = re.findall(r'n:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:',text)
    assert len(entries)==N and all(int(k)==i and abs(int(q)*a/b-pts[ids[i]])<1e-6
                                   for i,(k,q) in enumerate(entries))
    temp.replace(LAB/'raw.bgr')


def encode(raw, cam):
    dst = LAB/f'q{cam}.mp4'
    if dst.exists():
        return dst
    tmp = LAB/f'q{cam}.part.mp4'
    cmd = ['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','864x486',
           '-r','2','-i','pipe:0','-an','-c:v','libx264','-threads','4','-pix_fmt','yuv420p',
           '-preset','medium','-crf','18',str(tmp)]
    with sp.Popen(cmd,stdin=sp.PIPE) as p:
        for images in raw:
            p.stdin.write(images[cam])
        p.stdin.close()
        assert not p.wait()
    tmp.replace(dst)
    return dst


def drift(raw, paths):
    # Luma-proxy differences and a descriptive local nearest-in-time check, never a retiming operation.
    def thumb(im):
        return cv.resize(cv.cvtColor(im,cv.COLOR_BGR2GRAY),(160,90),interpolation=cv.INTER_AREA)
    arr = np.array([[thumb(im) for im in seq] for seq in raw],np.int16)
    errors, nearest, motion = [], [], []
    for k, ims in logged_pairs(paths):
        errors.append([cv.norm(x,y,cv.NORM_L1)/x.size for x,y in zip(ims,raw[k])])
        if 2<=k<N-2:
            small = np.array([thumb(f) for f in ims],np.int16)
            diff = np.abs(arr[k-2:k+3]-small).mean(axis=(2,3))
            nearest.append((diff[2] <= diff.min(axis=0)).astype(int))
            motion.append(np.abs(arr[k]-arr[k-1]).mean(axis=(1,2)))
    v=np.array(nearest)
    return dict(mean_abs_bgr=np.mean(errors,axis=0).tolist(), n=len(v),
                center_best=v.sum(axis=0).tolist(), p95_panel_change=np.percentile(motion,95,axis=0).tolist())


def main():
    start=perf_counter()
    if (LAB/'inputs.json').exists():
        raise SystemExit('Input seal exists')
    pts,ids,mats=grid()
    if not (LAB/'raw.bgr').exists():
        recover(pts,ids,mats)
    raw=panel_cache()
    _,meta=vm.source('site')
    anchors = [r for r in meta if r['tick'] is not None]
    assert len(anchors)==124
    for i,r in enumerate(anchors):
        assert int(r['key'])==ids[i*20] and r['tick']==100*i
        assert [hashlib.sha256(f).hexdigest() for f in raw[i*20]]==r['pixel']
    print('verified R anchors',len(anchors)*3,flush=True)
    p=media_files()
    q=[encode(raw,c) for c in range(3)]
    write(LAB/'inputs.json',dict(R=sha(LAB/'raw.bgr'),P=list(MP_HASH),Q=[sha(f)for f in q],
          source=SRC_SHA,grid=GRID_SHA,pts=PTS_SHA, checked_anchor_panels=372,
          age_max_ms=float(1000*(np.arange(N)/2-pts[ids]).max()),
          difference=dict(P=drift(raw,p),Q=drift(raw,q)),code=sha(ROOT/'matched_heads/prepare.py'),
          seconds=perf_counter()-start))
    print('prepared',sha(LAB/'inputs.json'),flush=True)


if __name__=='__main__':
    main()
