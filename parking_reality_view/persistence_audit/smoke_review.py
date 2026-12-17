"""Opt-in GUI smoke test on synthetic displays only. Does not read private inputs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import tkinter as tk
import tkinter.messagebox as dialogs

import numpy as np
import pa_review as review


def run():
    root=tk.Tk()
    root.withdraw()
    queue = [(1,1),(1,2)]
    pics = np.zeros((2,486,864,3),np.uint8)
    pics[0,120:240,45:100,1]=200
    inputs=SimpleNamespace(raw_frames=lambda _:[((1,i),img) for i,img in enumerate(pics)])
    with TemporaryDirectory() as t:
        folder = Path(t)
        events = {}
        original = tk.Canvas.bind
        def remember(widget, seq, callback, *args):
            events[seq] = callback
            return original(widget,seq,callback,*args)
        def exercise():
            canvas = next(x for x in root.winfo_children() if isinstance(x,tk.Canvas))
            assert (canvas.photo.width(),canvas.photo.height())==(864,486)
            assert canvas.photo.get(56,130)==(0,200,0)
            bar = next(x for x in root.winfo_children() if isinstance(x,tk.Frame))
            edit,unk,complete = bar.winfo_children()
            def drag(b):
                events[f"<ButtonPress-{b}>"](SimpleNamespace(x=100,y=240,num=b))
                events[f"<ButtonRelease-{b}>"](SimpleNamespace(x=45,y=120,num=b))
            drag(1)
            edit.invoke()
            drag(1)
            complete.invoke()
            drag(3)
            complete.invoke()
            assert not (folder/"01-2.json").exists()
            unk.invoke()
        with patch.dict("sys.modules",{"pa_io":inputs}),patch.object(review,"order",return_value=queue),\
             patch.object(review,"vault",return_value=({1:1},folder,{})),patch.object(tk,"Tk",return_value=root),\
             patch.object(dialogs,"askyesno",return_value=True),patch.object(dialogs,"showwarning") as warn,\
             patch.object(tk.Canvas,"bind",remember),patch.object(root,"mainloop",side_effect=exercise):
            review.annotate("first")
            warn.assert_called_once()
        a,b = [json.loads((folder/f"01-{n}.json").read_bytes()) for n in (1,2)]
        assert a["view_complete"] and a["all_boxes_xyxy"]==[[45,120,100,240]]
        assert not b["view_complete"] and b["uncertain_regions"]==a["all_boxes_xyxy"]
        print("Hidden synthetic review: rendered, undo, save, incomplete guard and separate outputs passed")


if __name__=="__main__":
    run()
