"""Capture the real Chrome render, using only the chosen public/local HTML."""
import argparse
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request
import json

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "study84"))
from browser84 import DevTools, create_connection


def record(chrome, html, capture, screenshot, movie=None):
    capture.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    flags = [str(chrome), "--headless=new", "--disable-background-networking", "--disable-gpu",
             f"--remote-debugging-port={port}", "--remote-allow-origins=*",
             f"--user-data-dir={capture / 'chrome'}", html.resolve().as_uri()]
    process = subprocess.Popen(flags, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for attempt in range(60):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=2) as res:
                    page = next(p for p in json.load(res) if p["type"] == "page")
                    break
            except (OSError, StopIteration):
                time.sleep(.15)
        else:
            raise RuntimeError("Chrome page did not start")
        channel = create_connection(page["webSocketDebuggerUrl"], timeout=25)
        try:
            cdp = DevTools(channel)
            cdp.command("Page.enable")
            cdp.command("Emulation.setDeviceMetricsOverride", width=1280, height=840,
                        deviceScaleFactor=1, mobile=False)
            for attempt in range(60):
                ready = cdp.expression("document.documentElement.dataset.rendered === 'yes'")
                if ready:
                    break
                time.sleep(.15)
            else:
                raise RuntimeError("HTML did not render")
            count = cdp.expression("document.querySelectorAll('button').length")
            cdp.expression("choose(1); document.fonts.ready.then(()=>true)")
            cdp.image(screenshot)
            if movie:
                for i in range(count):
                    cdp.expression(f"choose({i}); document.fonts.ready.then(()=>true)")
                    cdp.image(capture / f"frame-{i:02d}.png")
        finally:
            channel.close()
    finally:
        process.terminate()
        process.wait(timeout=10)
    if movie:
        subprocess.run(["ffmpeg","-y","-v","error","-framerate","1/2","-i",str(capture/"frame-%02d.png"),
                        "-frames:v",str(count * 48),"-vf","fps=24","-c:v","libx264",
                        "-pix_fmt","yuv420p","-movflags","+faststart",str(movie)],check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("chrome", "html", "capture", "screenshot"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--movie", type=Path)
    record(**vars(parser.parse_args()))
