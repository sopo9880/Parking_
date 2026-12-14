"""Public model download only. This process has no input loaders or telemetry."""
from pathlib import Path
from hashlib import sha256
import os
import requests

ROOT=Path(os.getenv('PARKING_DETECTOR',Path(os.environ['LOCALAPPDATA'])/'ParkingDetectorQuality'))
RF='1b5b672408f86dd38e05dd3cf3f2e0834e545a59'
REPO='Roboflow/rf-detr-medium'
ITEMS={
    'yolo26m.pt': ('https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m.pt',
                   '401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7'),
}


def fetch(target, url, expected):
    if not target.is_file():
        part=target.with_suffix('.download')
        with requests.get(url,stream=True,timeout=(15,75)) as response:
            if response.status_code!=200:
                raise RuntimeError(f'Unable to download {target.name}: HTTP {response.status_code}')
            with part.open('wb') as fp:
                for chunk in response.iter_content(1024*256):
                    fp.write(chunk)
        if sha256(part.read_bytes()).hexdigest()!=expected:
            raise ValueError('Mismatched model hash: '+target.name)
        part.replace(target)
    if sha256(target.read_bytes()).hexdigest()!=expected:
        raise ValueError('Changed model: '+target.name)
    print(target.name, target.stat().st_size,expected,flush=True)


def acquire():
    if any((p/'.git').exists() for p in [ROOT,*ROOT.parents]):
        raise ValueError('Use a directory outside git')
    root=ROOT/'weights'
    root.mkdir(exist_ok=True,parents=True)
    hf=root/'rf-detr-medium'
    hf.mkdir(exist_ok=True)
    for name,(url,expected) in ITEMS.items():
        fetch(root/name,url,expected)
    response=requests.get('https://huggingface.co/api/models/'+REPO+'/revision/'+RF+'?blobs=true',timeout=30)
    response.raise_for_status()
    data=response.json()
    assert data['sha']==RF
    files={x['rfilename']:x for x in data['siblings']}
    for name in ['config.json','preprocessor_config.json','model.safetensors']:
        url='https://huggingface.co/'+REPO+'/resolve/'+RF+'/'+name
        if 'lfs' in files[name]:
            checksum=files[name]['lfs']['sha256']
        else:
            from hashlib import sha1
            body=requests.get(url,timeout=45)
            body.raise_for_status()
            b=body.content
            if sha1(b'blob '+str(len(b)).encode()+b'\x00'+b).hexdigest()!=files[name]['blobId']:
                raise ValueError('Unexpected configuration')
            checksum=sha256(b).hexdigest()
        fetch(hf/name,url,checksum)


if __name__=='__main__':
    acquire()
