"""Loopback research player. Serve only known GET assets, never an arbitrary file."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import os
import re
import socket
from urllib.parse import urlsplit
from urllib.request import urlopen
import webbrowser

BASE=Path(__file__).resolve().parent
ROOT=Path(os.getenv('OVERLAP_OUT',Path(os.environ['LOCALAPPDATA'])/'ParkingTemporalOverlap'))
MEDIA=Path(os.environ['LOCALAPPDATA'])/'ParkingHumanValidation/media'
FILES={'/':(BASE/'viewer.html','text/html; charset=utf-8'),
       '/summary':(BASE.parent/'reports/temporal-overlap/index.html','text/html; charset=utf-8'),
       '/local':(ROOT/'replay-private.json','application/json'),
       **{'/'+c+'.mp4':(MEDIA/(c+'.mp4'),'video/mp4') for c in ['top_left','bottom_left','bottom_right']}}


def span(value,size):
    match=re.fullmatch(r'bytes=(\d*)-(\d*)',value)
    if not match or not any(match.groups()):return None
    a,b=match.groups()
    start=int(a) if a else max(size-int(b),0)
    end=min(size-1,int(b)) if a and b else size-1
    if start>end:return None
    return start,end


class LocalServer(ThreadingHTTPServer):
    # Windows HTTPServer's default REUSEADDR can silently create two listeners.
    allow_reuse_address = (os.name != 'nt')

    def server_bind(self):
        if hasattr(socket,'SO_EXCLUSIVEADDRUSE'):
            self.socket.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
        super().server_bind()


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def do_HEAD(self):
        self.do_GET(head=True)

    def do_GET(self,head=False):
        if self.headers.get('Host') not in ('127.0.0.1:8791','localhost:8791'):
            return self.send_error(403)
        key=urlsplit(self.path).path
        if key not in FILES:return self.send_error(404)
        path,mime=FILES[key]
        if not path.is_file():return self.send_error(404)
        size=path.stat().st_size
        request=self.headers.get('Range')
        pair=span(request,size) if request else (0,size-1)
        if not pair:
            self.send_response(416)
            self.send_header('Content-Range',f'bytes */{size}')
            self.end_headers()
            return
        first,last=pair
        self.send_response(206 if request else 200)
        self.send_header('Content-Type',mime)
        self.send_header('Cache-Control','private, no-store')
        self.send_header('Cross-Origin-Resource-Policy','same-origin')
        self.send_header('X-Frame-Options','DENY')
        self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'")
        self.send_header('X-Parking-Viewer','temporal-overlap')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Accept-Ranges','bytes')
        self.send_header('Content-Length',str(last-first+1))
        if request:self.send_header('Content-Range',f'bytes {first}-{last}/{size}')
        self.end_headers()
        if head:return
        try:
            with path.open('rb') as f:
                f.seek(first)
                left=last-first+1
                while left:
                    data=f.read(min(256*1024,left))
                    if not data:break
                    self.wfile.write(data)
                    left-=len(data)
        except (ConnectionResetError,BrokenPipeError,ConnectionAbortedError):
            return


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--quiet',action='store_true')
    a=p.parse_args()
    url='http://127.0.0.1:8791/'
    for k,(path,_) in FILES.items():
        if k!='/summary' and not path.is_file():raise FileNotFoundError(path)
    try:
        server=LocalServer(('127.0.0.1',8791),Handler)
    except OSError:
        with urlopen(url,timeout=2) as resp:
            if resp.headers.get('X-Parking-Viewer')!='temporal-overlap':
                raise RuntimeError('Port 8791 is in use by another application')
        if not a.quiet:webbrowser.open(url)
        print('Already running',url)
        raise SystemExit(0)
    if not a.quiet:webbrowser.open(url)
    print(url,flush=True)
    server.serve_forever()
