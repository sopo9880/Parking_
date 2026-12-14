"""Public validation archive download only. Does not import any project data."""
from pathlib import Path
from hashlib import file_digest
import requests
import os

FILE='VisDrone2019-DET-val.zip'
URL='https://github.com/ultralytics/assets/releases/download/v0.0.0/'+FILE
EXPECTED='abeea063037e5d20398837deb11084e652402a34ddf4f207bdf541a6f2a35ef9'


if __name__=='__main__':
    folder=Path(os.environ.get('PARKING_DETECTOR',Path(os.environ['LOCALAPPDATA'])/'ParkingDetectorQuality')).resolve()
    assert not any((p/'.git').exists() for p in (folder,*folder.parents))
    folder.mkdir(exist_ok=True,parents=True)
    dest=folder/FILE
    target=dest if dest.exists() else dest.with_suffix('.writing')
    if target!=dest:
        with requests.get(URL,stream=True,timeout=(10,55)) as r,target.open('wb') as o:
            r.raise_for_status()
            for p in r.iter_content(524288):o.write(p)
    with target.open('rb') as f:
        assert file_digest(f,'sha256').hexdigest()==EXPECTED
    if dest!=target:target.replace(dest)
    print(FILE,EXPECTED)
