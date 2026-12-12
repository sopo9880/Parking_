"""Public-only downloads for research. No field file is opened by this module."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen
import zipfile

import numpy as np
from transfer import PUBLIC, ROWS, COLS, N, checksum

EPFL_URL='https://documents.epfl.ch/groups/d/di/disal-sem/public/'
WT_URL='https://documents.epfl.ch/groups/c/cv/cvlab-unit/www/data/Wildtrack/Wildtrack_dataset_full.zip'
SYN_URL='https://drive.usercontent.google.com/download?id=1OTuPwZFq9BN7mbfovJ0XRwFJyXU_WxwA&export=download&confirm=t'
ASSETS={
    'epfl-images.zip':(EPFL_URL+'multiclass_ground_truth_images.zip',None,
                       '10c46701adb4150f469ac74f4f7fde7b858f353cb4e8ee95d103cc0a4410b86a'),
    'multiclass_ground_truth.zip':(EPFL_URL+'multiclass_ground_truth.zip',None,
                       '3cf3ebe9c40762f69071110dffd8b63102fa7ba4254730af3ef66be45c45021d'),
    'synthehicle.gt':(SYN_URL,None,'69afbe5838a0e96228286ee2ca3152e1319243e59e759c7ab93aae3a3d946fc7'),
    'wt-head':(WT_URL,(0,1099999),'3dfeca617f383b941d909fd224d2320ad47adfc3b0114d827c7afb267b4bcc88'),
    'wt-index':(WT_URL,(6807496358-396570,6807496357),
                '6157910a164226db260184206bfa66541e176f1edca6cf22c34df3fbe6250e4d'),
}


def asset(name):
    p=PUBLIC/name
    if not p.is_file() or checksum(p)!=ASSETS[name][2]:
        raise ValueError(f'Check public file and hash: {name}')
    return p


def download(name):
    url,limits,expected=ASSETS[name]
    path=PUBLIC/name
    if path.exists():
        return asset(name)
    PUBLIC.mkdir(parents=True,exist_ok=True)
    req=Request(url)
    if limits:
        req.add_header('Range','bytes=%d-%d'%limits)
    with urlopen(req,timeout=120) as stream:
        if limits and stream.status!=206:
            raise OSError('Server must support byte ranges for this large public archive')
        content=stream.read(35_000_000)
    if hashlib.sha256(content).hexdigest()!=expected:
        raise ValueError(f'Unexpected public payload for {name}')
    path.write_bytes(content)
    return path


def wildtrack():
    """Read the 400 JSON labels only. Original ZIP entry offsets wrap past 4 GiB."""
    index=asset('wt-index')
    head=asset('wt-head').read_bytes()
    with zipfile.ZipFile(index) as z:
        rows=sorted([f for f in z.infolist() if f.filename.startswith(
            'Wildtrack_dataset/annotations_positions/') and f.filename.endswith('.json')],
            key=lambda f:f.filename)
        assert len(rows)==400
        mapping=[]
        for info in rows:
            start=info.header_offset+6807496358-index.stat().st_size-2**32
            if not (head[start:start+4]==b'PK\x03\x04' and info.compress_type==8):
                raise ValueError('Unsupported ZIP layout')
            import struct,zlib
            length,extra=struct.unpack_from('<HH',head,start+26)
            pos=start+30+length+extra
            raw=zlib.decompress(head[pos:pos+info.compress_size],-15)
            if zlib.crc32(raw)!=info.CRC:raise ValueError('Partial archive checksum failed')
            obs=[[] for _ in range(7)]
            for person in json.loads(raw):
                for v in person['views']:
                    if v['xmax']<=v['xmin'] or v['ymax']<=v['ymin']:continue
                    obs[v['viewNum']].append([(v['xmin']+v['xmax'])/3840,
                                              v['ymax']/1080,person['personID']])
            mapping.append(obs)
    return mapping


def synthehicle():
    with zipfile.ZipFile(asset('synthehicle.gt')) as z:
        for scene in sorted(set(n.split('/')[0] for n in z.namelist())):
            files=sorted(n for n in z.namelist() if n.startswith(scene+'/') and n.endswith('/gt/gt.txt'))
            # Keep scene pixels in normalized image coordinates and IDs only for scoring.
            samples=[[[] for _ in files] for _ in range(360)]
            for j,f in enumerate(files):
                data=np.loadtxt(BytesIO(z.read(f)),delimiter=',',ndmin=2)
                for frame,key,x,y,w,h,*_ in data[data[:,0]%5==1]:
                    if w>0 and h>0:
                        samples[int(frame)//5][j].append([(x+.5*w)/1920,(y+h)/1080,int(key)])
            yield scene,samples


def encode(xy):
    """Linear interpolation in the image planes, without an identity channel."""
    if len(xy)==0:return np.zeros((0,N))
    p=np.asarray(xy)
    if p.ndim!=2 or p.shape[1]!=2:raise ValueError("Only (x,y) may enter the map")
    coords=np.clip(p*[COLS,ROWS]-.5,0,[COLS-1,ROWS-1])
    u,v=np.floor(coords).astype(int).T
    du,dv=(coords-np.column_stack((u,v))).T
    out=np.zeros((len(p),N))
    for i in (0,1):
        for j in (0,1):
            cell=np.minimum(v+j,ROWS-1)*COLS+np.minimum(u+i,COLS-1)
            out[np.arange(len(p)),cell]+=(du if i else 1-du)*(dv if j else 1-dv)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--download',action='store_true',help='Public datasets only')
    args=parser.parse_args()
    for f in ASSETS:print((download(f) if args.download else asset(f)).name,flush=True)
