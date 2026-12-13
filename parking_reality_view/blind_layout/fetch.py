"""Fetch only the published annotation subset, never any video or site information."""
import hashlib
import os
import time
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from storage import ROOT, DLP, DYNAMIC, save, sha, private_dir

API = 'https://zenodo.org/api/records/10084683'
DOI = '10.5061/dryad.tht76hf5b'


def selected():
    files = ['README.md']
    for i in range(1,31):
        fields = ['obstacles']
        if i in DYNAMIC:
            fields += ['agents','frames','instances','scene']
        files += [f'DJI_{i:04d}_{key}.json' for key in fields]
    return files


def verify(path, row):
    if not path.exists() or path.stat().st_size != row['size']:
        return False
    h = hashlib.md5(usedforsecurity=False)
    with path.open('rb') as f:
        for data in iter(lambda: f.read(1024*1024), b''):
            h.update(data)
    return row['checksum'] == 'md5:'+h.hexdigest()


def download():
    private_dir()
    DLP.mkdir(exist_ok=True)
    client = requests.Session()
    client.mount('https://', HTTPAdapter(max_retries=Retry(total=3, backoff_factor=2,
                 status_forcelist=(429, 502, 503, 504),allowed_methods=['GET'])))
    meta = client.get(API, timeout=30)
    meta.raise_for_status()
    rec = meta.json()
    assert rec['doi'] == DOI and rec['metadata']['license']['id']=='cc-zero'
    index = {item['key']:item for item in rec['files']}
    catalog = []
    for name in selected():
        src = index[name]
        file = DLP/name
        url = src['links']['self']
        assert url == API+'/files/'+name+'/content'
        if not verify(file, src):
            partial = file.with_suffix(file.suffix+'.partial')
            with client.get(url, stream=True, timeout=(15, 90)) as resp, partial.open('wb') as dst:
                resp.raise_for_status()
                for data in resp.iter_content(1024*1024):
                    dst.write(data)
            if not verify(partial, src):
                raise ValueError('Invalid remote file '+name)
            os.replace(partial, file)
            time.sleep(.2)
        catalog.append(dict(file=name, bytes=src['size'], sha256=sha(file), published=src['checksum']))
        print(f'{len(catalog)}/{len(selected())} {name} verified',flush=True)
    save(ROOT/'source.json',dict(record=10084683,doi=DOI,license_metadata='CC0-1.0',files=catalog,
           total_bytes=sum(x['bytes'] for x in catalog)))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Do not disable assertions')
    download()
