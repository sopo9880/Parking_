"""Public predictions only: a time-independent digest for each native mask arm."""
import base64
import hashlib
import json
import struct
import zlib

from data import LAB, ARMS, save, sha, require
from registry import locked, packets, open_packet, PHOTO_DIGEST


def stream(h, data):
    h.update(struct.pack('<Q',len(data)))
    h.update(data)


def add(hashes, observation, key):
    for m, h in hashes.items():
        anchors=observation['boxes'][m if m in 'VHY' else 'Y']
        stream(h,key)
        stream(h,struct.pack('<I',len(anchors)))
        for x,y,r,b in anchors:
            stream(h,struct.pack('<4d',x,y,r,b))
        if m=='R':
            continue
        items=observation['masks'][m]
        require(len(items)==len(anchors),'anchor mismatch')
        for x,y,w,a,raw in items:
            stream(h,struct.pack('<4I',x,y,w,a))
            data=zlib.decompress(base64.b64decode(raw,validate=True)) if raw else b''
            require(len(data)==(w*a+7)//8,'short mask')
            stream(h,data)


def run():
    rows=locked()['public']
    hashes={k:hashlib.sha256() for k in ARMS}
    for i,j,r,dst in packets(rows,'public'):
        add(hashes,open_packet(i,j,r,dst),bytes.fromhex(r['pixel']))
    record=dict(inputs=PHOTO_DIGEST, frames=len(rows), code=sha(__file__),
                methods={k:h.hexdigest() for k,h in hashes.items()})
    save(LAB/'public-fingerprints.json',record, True)
    print('Public VM01 digests (times excluded; R is fully specified by the boxes):')
    print(json.dumps(record, indent=2))


if __name__=='__main__':
    run()
