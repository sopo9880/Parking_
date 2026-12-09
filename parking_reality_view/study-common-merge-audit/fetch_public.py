"""Fetch only preregistered ZIP members from the KITTI Tracking training split."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from struct import unpack_from
from zlib import crc32,decompress
from functools import lru_cache
from hashlib import sha256
import io
import json
from pathlib import Path
import time
from urllib.request import Request,urlopen
from zipfile import ZipFile


class RangeFile(io.RawIOBase):
    block=1<<20

    def __init__(self,url):
        self.url=url
        with urlopen(Request(url,method="HEAD"),timeout=20) as reply:
            self.length=int(reply.headers["Content-Length"])
            self.etag=reply.headers["ETag"]
        self.offset=0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self,offset,whence=0):
        self.offset=offset+(0,self.offset,self.length)[whence]
        if self.offset<0:
            raise ValueError("Negative archive offset")
        return self.offset

    @lru_cache(maxsize=24)
    def chunk(self,offset):
        end=min(self.length,offset+self.block)-1
        for attempt in range(3):
            try:
                req=Request(self.url,headers={"Range":f"bytes={offset}-{end}","If-Match":self.etag})
                with urlopen(req,timeout=25) as reply:
                    expected=f"bytes {offset}-{end}/{self.length}"
                    if reply.status!=206 or reply.headers["Content-Range"]!=expected:
                        raise ValueError("Server did not honor the exact archive byte range")
                    return reply.read()
            except OSError:
                if attempt==2:
                    raise
                time.sleep(1)

    def read(self,count=-1):
        if self.offset>=self.length:
            return b""
        final=self.length if count<0 else min(self.length,self.offset+count)
        output=[]
        while self.offset<final:
            offset=self.offset//self.block*self.block
            end=min(final,offset+self.block)
            part=self.chunk(offset)[self.offset-offset:end-offset]
            if len(part)!=end-self.offset:
                raise OSError("Short archive response")
            output.append(part)
            self.offset=end
        return b"".join(output)


def read_member(meta,url,etag,length):
    start=meta.header_offset
    end=min(length-1,start+30+65535*2+meta.compress_size)
    expected=f"bytes {start}-{end}/{length}"
    for attempt in range(3):
        try:
            request=Request(url,headers={"Range":f"bytes={start}-{end}","If-Match":etag})
            with urlopen(request,timeout=30) as reply:
                if reply.status!=206 or reply.headers["Content-Range"]!=expected:
                    raise ValueError("Incorrect ZIP member response range")
                body=reply.read()
            break
        except OSError:
            if attempt==2:
                raise
    if body[:4]!=b"PK\x03\x04":
        raise ValueError("ZIP local header missing")
    namesize,extrasize=unpack_from("<HH",body,26)
    if body[30:30+namesize].decode("utf-8")!=meta.filename:
        raise ValueError("ZIP local and central directory names differ")
    offset=30+namesize+extrasize
    encoded=body[offset:offset+meta.compress_size]
    if meta.compress_type==0:
        data=encoded
    elif meta.compress_type==8:
        data=decompress(encoded,-15)
    else:
        raise ValueError("Unsupported compression")
    if len(data)!=meta.file_size or crc32(data)!=meta.CRC:
        raise ValueError("ZIP member integrity check failed")
    return data


def fetch(out):
    protocol=json.loads(Path(__file__).with_name("public_protocol.json").read_bytes())
    out.mkdir(parents=True,exist_ok=True)
    selected=[]
    with RangeFile(protocol["archive"]) as stream,ZipFile(stream) as archive:
        for seq,start,end in protocol["windows"]:
            for frame in range(start,end+1,protocol["frame_stride"]):
                meta=archive.getinfo(f"training/image_02/{seq}/{frame:06}.png")
                selected.append((f"{seq}-{frame:06}.png",meta))

        def get(entry):
            name,meta=entry
            target=out/name
            data=target.read_bytes() if target.exists() else b""
            if len(data)!=meta.file_size or crc32(data)!=meta.CRC:
                data=read_member(meta,stream.url,stream.etag,stream.length)
                target.write_bytes(data)
            return name,sha256(data).hexdigest()

        with ThreadPoolExecutor(max_workers=12) as pool:
            reference=dict(pool.map(get,selected))
        print(f"Verified {len(reference)} public frames",flush=True)
        (out/"seal.json").write_text(json.dumps({"etag":stream.etag,"images":reference},
                                                indent=2)+"\n",encoding="utf-8")

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    fetch(cli.parse_args().out)
