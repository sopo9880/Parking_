"""Public VM01 packets only. Never reads site packets, photos, or weights."""
import os,sys,json,hashlib,struct
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
VM=ROOT/'vehicle_masks'
BASE=Path(os.environ['LOCALAPPDATA'])
LAB=Path(os.environ.get('VM01_STORE',BASE/'ParkingVehicleMasks20261217'))
SRC=Path(os.environ.get('VM01_INPUTS',BASE/'ParkingDetectorQuality'))
sys.path.insert(0,str(VM))
from data import unpack as mask,RAW
from fingerprints import add
from registry import photosig
from hashlib import sha256
def read(p):return json.loads(p.read_text('utf-8-sig'))
def public(write_tag=None):
    path=SRC/'public-private.json'
    data=path.read_bytes()
    if sha256(data).hexdigest()!=RAW['public'][1]:raise ValueError('unexpected metadata')
    rows=[r for r in json.loads(data) if r['source'] in ('cnr','pk_camera') or r['source']=='ndis' and not r['key'].startswith('test/')]
    photosig(rows)
    h={'Y':sha256()}
    for i,row in enumerate(rows):
        o=read(LAB/'public'/f'{i:04d}-0.json')
        if o['pixel']!=row['pixel'] or o['index']!=i or o['part']!=0:raise ValueError('source mismatch')
        add(h,o['out'],bytes.fromhex(row['pixel']))
        label=row['source']
        group='cam'+row['key'].split('/')[0] if label=='cnr' else ('UFPR05' if label=='pk_camera' else ('NDIS_day' if row['key'].startswith('train/') else 'NDIS_night'))
        yield i,row,group,o['out']
    expected=read(ROOT/'reports'/'vehicle-masks'/'public-fingerprints.json')['methods']['Y']
    if h['Y'].hexdigest()!=expected:raise ValueError('frozen Y digest mismatch')
