"""Optional observer-only offline review. No marker proposal, vehicle count or label is loaded."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def validate(item):
    if type(item["sample"])!=int or not 1<=item["sample"]<=24:
        raise ValueError("Bad sample")
    if type(item["panel"])!=int or not 1<=item["panel"]<=3:
        raise ValueError("Bad panel")
    if type(item["view_complete"])!=bool:
        raise ValueError("Explicit decision required")
    for name in ("all_boxes_xyxy","uncertain_regions"):
        if not isinstance(item[name],list):
            raise ValueError("Boxes must be a list")
        for b in item[name]:
            if len(b)!=4 or any(type(z)!=int for z in b):
                raise ValueError("Expected four integral coordinates")
            x,y,u,v = b
            if not (0<=x<u<=864 and 0<=y<v<=486):
                raise ValueError("Out of bounds")
    if item["uncertain_regions"] and item["view_complete"]:
        raise ValueError("Cannot certify an ambiguous image")
    if type(item["visible_vehicle_count"])!=int or item["visible_vehicle_count"]!=len(item["all_boxes_xyxy"]):
        raise ValueError("Count/box mismatch")


def order(reviewer):
    if reviewer not in ("first","second"):
        raise ValueError("Only named blank forms")
    return sorted(((s,p) for s in range(1,25) for p in range(1,4)),
                  key=lambda k:sha256(f"PA01/{reviewer}/{k}".encode()).digest())


def vault(reviewer):
    """Read only the blind dispatch list. Neither detector results nor prior judgments are inputs."""
    from pa_io import WORK,OP
    folder = OP/"review"
    src = folder/"private-sample.json"
    stamp = sha256(src.read_bytes()).hexdigest()
    queue = json.loads(src.read_bytes())
    mapping = {r["sample"]:r["key"] for r in queue}
    assert sorted(mapping)==list(range(1,25)) and len(set(mapping.values()))==24
    workspace = WORK/"blind"/stamp/reviewer
    path = folder/(reviewer+".json")
    records = json.loads(path.read_bytes())
    assert len(records)==72 and {(r["sample"],r["panel"]) for r in records}==set(order(reviewer))
    done = {}
    for s,p in order(reviewer):
        file = workspace/f"{s:02d}-{p}.json"
        if file.exists():
            row = json.loads(file.read_bytes())
            validate(row)
            assert (row["sample"],row["panel"])==(s,p)
            done[s,p]=row
    return mapping,workspace,done


def commit_one(path,row):
    """Exclusive new-file creation: never modify a submitted result or the original blank forms."""
    validate(row)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8",newline="\n") as f:
        f.write(json.dumps(row,ensure_ascii=False)+"\n")


def annotate(reviewer):
    import tkinter as tk
    from tkinter import messagebox
    from pa_io import raw_frames
    mapping,folder,done = vault(reviewer)
    todo = [q for q in order(reviewer) if q not in done]
    if not todo:
        return
    wanted = {(mapping[s],p-1) for s,p in todo}
    frames = {k:im for k,im in raw_frames("site") if k in wanted}
    assert set(frames)==wanted
    app = tk.Tk()
    app.title("PA01 · 로컬 독립 검수")
    status = tk.StringVar()
    tk.Label(app,textvariable=status,font=("Malgun Gothic",12),pady=8).pack()
    canvas = tk.Canvas(app,width=864,height=486,highlightthickness=0)
    canvas.pack()
    tk.Label(app,text="왼쪽 드래그: 차량 한 대   |   오른쪽: 불확실 구역   |   Z: 취소   |   Esc: 나중에 계속").pack()
    marks = []
    start = []
    def load():
        if not todo:
            app.destroy()
            return
        s,p = todo[0]
        image = frames[mapping[s],p-1]
        ppm = b"P6\n864 486\n255\n"+image[:,:,::-1].tobytes()
        canvas.photo = tk.PhotoImage(data=ppm,format="PPM")
        canvas.delete("all")
        canvas.create_image(0,0,anchor="nw",image=canvas.photo)
        start.clear()
        marks.clear()
        redraw()
    def redraw():
        canvas.delete("box")
        for k,rect in marks:
            canvas.create_rectangle(*rect,outline="#38e5e1" if k==1 else "#ffad29",width=2,tags="box")
        status.set(f"{73-len(todo)} / 72     차량 {sum(k==1 for k,_ in marks)}     "
                   f"불확실 구역 {sum(k==3 for k,_ in marks)}     보이는 차량 전체를 표시하세요")
    def pos(e):
        return [max(0,min(864,e.x)), max(0,min(486,e.y))]
    def begin(e):
        start[:] = pos(e)
    def draw(e):
        if not start:
            return
        canvas.delete("active")
        canvas.create_rectangle(*start,*pos(e),outline="white",dash=(4,2),tags="active")
    def finish(e):
        if not start:
            return
        canvas.delete("active")
        x,u = sorted([start[0],pos(e)[0]])
        y,v = sorted([start[1],pos(e)[1]])
        if u>x and v>y:
            marks.append((e.num,[x,y,u,v]))
        start.clear()
        redraw()
    def undo(e=None):
        if marks:
            marks.pop()
            redraw()
    def submit(ok):
        sure = [b for k,b in marks if k==1]
        unsure = [b for k,b in marks if k==3]
        if ok and unsure:
            messagebox.showwarning("미확정","불확실 구역이 있습니다. 불확실로 기록해 주세요.")
            return
        if not messagebox.askyesno("판독 저장",f"차량 {len(sure)}대, 불확실 구역 {len(unsure)}곳, "
                                   +("완료" if ok else "미확정")+"로 기록할까요? 저장 후 수정할 수 없습니다."):
            return
        s,p = todo[0]
        row = dict(sample=s,panel=p,visible_vehicle_count=len(sure), all_boxes_xyxy=sure,
                   uncertain_regions=unsure,view_complete=ok,notes=None)
        commit_one(folder/f"{s:02d}-{p}.json",row)
        todo.pop(0)
        load()
    for b in (1,3):
        canvas.bind(f"<ButtonPress-{b}>",begin)
        canvas.bind(f"<B{b}-Motion>",draw)
        canvas.bind(f"<ButtonRelease-{b}>",finish)
    app.bind("<Escape>",lambda e:app.destroy())
    app.bind("z",undo)
    toolbar = tk.Frame(app)
    toolbar.pack(pady=8)
    for label,cmd in (("마지막 상자 취소",undo),("불확실로 기록",lambda:submit(False)),
                      ("전수 확인 완료",lambda:submit(True))):
        tk.Button(toolbar,text=label,command=cmd).pack(side="left",padx=5)
    load()
    app.mainloop()


def status():
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching
    import numpy as np
    from pa_core import iou
    a,b = [vault(v)[2] for v in ("first","second")]
    complete = matches = 0
    for k in a.keys() & b.keys():
        if not a[k]["view_complete"] or not b[k]["view_complete"]:
            continue
        complete += 1
        x,y = [np.asarray(v[k]["all_boxes_xyxy"],float).reshape(-1,4) for v in (a,b)]
        if len(x)!=len(y):
            continue
        pairs = maximum_bipartite_matching(csr_matrix(iou(x,y)>=.5),perm_type="column")
        matches += int((pairs>=0).sum()==len(x))
    print("Saved per observer:",len(a),len(b),"; both marked complete:",complete,
          "; same count and fully paired boxes:",matches)
    print("No automated truth assignment. Reviewer independence and disagreements require adjudication.")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotate",choices=("first","second"))
    args = parser.parse_args()
    if args.annotate:
        annotate(args.annotate)
    else:
        status()
