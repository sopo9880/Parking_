"""Serve only the local research assets on loopback."""
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from pathlib import Path
import os,shutil,webbrowser,sys
from functools import partial

folder=Path(os.environ['LOCALAPPDATA'])/'ParkingBananaValidation'
folder.mkdir(exist_ok=True)
for camera in ['top_left','bottom_left','bottom_right']:
    for suffix in ['.json','-boxes.json','-normal.png','-structure.png','-lines.png','-aisle.png','-B.png','-F.png','-before.png','-background.png']:
        shutil.copyfile(folder.parent/'ParkingBanana'/(camera+suffix),folder/(camera+suffix))
    src=folder.parent/'ParkingHumanValidation'/'media'/(camera+'.mp4')
    dest=folder/src.name
    if not dest.exists():
        os.link(src,dest)
shutil.copyfile(Path(__file__).with_name('viewer.html'),folder/'index.html')

class Local(SimpleHTTPRequestHandler):
    def list_directory(self,path):
        return self.send_error(403)

    def send_head(self):
        request=self.headers.get('Range')
        if request and request.startswith('bytes=') and self.path.endswith('.mp4'):
            path=Path(self.translate_path(self.path))
            size=path.stat().st_size
            first,_,last=request[6:].partition('-')
            start=int(first or 0)
            end=min(int(last or size-1),size-1)
            if start>end:
                return self.send_error(416)
            self.send_response(206)
            self.send_header('Content-Type','video/mp4')
            self.send_header('Accept-Ranges','bytes')
            self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
            self.send_header('Content-Length',str(end-start+1))
            self.end_headers()
            with path.open('rb') as stream:
                stream.seek(start)
                remaining=end-start+1
                while remaining:
                    block=stream.read(min(remaining,256*1024))
                    if not block:break
                    try:self.wfile.write(block)
                    except OSError:break
                    remaining-=len(block)
            return None
        return super().send_head()

url='http://127.0.0.1:8787/'
try:
    server=ThreadingHTTPServer(('127.0.0.1',8787),partial(Local,directory=str(folder)))
except OSError:
    webbrowser.open(url)
    sys.exit()
if '--quiet' not in sys.argv:webbrowser.open(url)
server.serve_forever()
