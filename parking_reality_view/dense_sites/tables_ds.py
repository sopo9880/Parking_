"""Generate the numerical appendix from public aggregates only (standard library)."""
from pathlib import Path
from collections import Counter
import json
from judge import metrics, quality

SRC = Path(__file__).resolve().parent
REPORT = SRC.parent/"reports/dense-sites"
NAMES = dict(H="H", D="D", R="R", seen="학습 시야", held="미학습 시야",
             seen75="학습 시야 확대", held75="미학습 시야 확대")
SETS = dict(V="V · CNR 홀수 5대",S="S · CNR 짝수 4대",U="U · UFPR05")


def load(n):
    return json.loads((REPORT/(n+".json")).read_bytes())


def pct(v,sign=False):
    if v is None:
        return "해당 없음"
    return (f"{v*100:+.2f}" if sign else f"{v*100:.2f}")+"%"


def delta(d):
    return pct(d,True)+"p" if d is not None else "해당 없음"


def cid(d):
    return f'{delta(d["low"])} ~ {delta(d["high"])}'


def num(v):
    return f"{v:,}"


def share(h,n):
    return f"{h:,}/{n:,} ({pct(h/n if n else None)})"


def name(c):
    return c.replace("cnr-camera-","C").upper()


def tables():
    c,r,x,j,u = load("counts")["data"],load("results"),load("cross-counts"),load("crossover"),load("runs")["data"]
    txt = ["# DS01 · 판정 수치와 보조 분석", "",
           "[요약](README.md) · [규약](../../dense_sites/PROTOCOL_ko.md) · [채점 설명](validation.md)",
           "", "비율은 반올림 전 정수 합에서 계산했다. 사진의 위치, 사진 쌍의 두 번 미적중, 시간에 따른 주석 변화는 단위가 다르다. H와 R은 대조군이며 D가 사전 지정 후보이다.", ""]
    line=txt.append
    def table(header,rows):
        line("|"+"|".join(header.split("/"))+"|")
        line("|:--|"+"--:|"*header.count("/"))
        for row in rows:
            line("|"+"|".join(str(z) for z in row)+"|")
        line("")
    for k,label in SETS.items():
        line("## "+label+"\n")
        m = r["metrics"][k]
        ref = c[k]["D"]["total"]
        line(f'사진 {ref["frames"]:,}장 · 유효 {ref["pairs"]:,}쌍 · 제외 {ref["skip"]}쌍 · 공통 주석 ID {ref["same"]:,}건 · 양쪽 I 미적중 {ref["neither"]:,}건.\n')
        line("### 두 위치와 연결을 동시에 복구\n")
        row=[]
        for a in ("H","R","D"):
            d = c[k][a]["total"]
            z=m[a]["link"]
            row.append([a,d["hit"],num(d["pred"]),num(d["neither"]),pct(z["precision"]),pct(z["recall"]),pct(z["f1"]),
                        share(d["tiny_hit"],d["tiny_neither"])])
        table("방법/적중/제안/기회/정밀도/재현율/F1/소형 적중·기회",row)
        if k!="U":
            line("날짜 재표집 95% 구간: "+", ".join(key+" "+cid(r["intervals"][k][key])
                                          for key in ("D-H","D-R"))+".\n")
        table("방법/양쪽 추가 적중·연결/양쪽 적중·미연결/한쪽만/둘 다 실패/제안 중 다른 ID/한쪽 미배정/양쪽 미배정",
              [[a]+[num(c[k][a]["total"][t]) for t in ("hit","detached","only","none","different",
                 "one_unassigned","both_unassigned")] for a in ("H","R","D")])
        line("왼쪽 네 항목을 더하면 기회다. 첫 항목과 오른쪽 세 항목을 더하면 제안 수다. 주석 미배정은 실물 부재 판정이 아니다.\n")
        line("### 사진별 독립 검출과 보존형 추가\n")
        row=[]
        for a in ("H","R","D"):
            for s in ("base","single","additional","cumulative"):
                if s=="base" and a!="H":
                    continue
                z=m[a][s]
                row.append([{"base":"I","single":a+" 단독","additional":a+" 추가분","cumulative":"I+"+a}[s],
                         num(z["hit"]),num(z["predicted"]),num(z["possible"]),
                         pct(z["precision"]),pct(z["recall"]),pct(z["f1"])])
        table("조건/적중/제안/기회/정밀도/재현율/F1",row)
        line("추가분은 I 미적중 정답에 한해서만 배정한다. 합산 행은 I 적중을 유지한 집계다. 추가분과 단독의 분모가 다르다.\n")
        table("조건/작은 정답/작은 I 적중/작은 단독 적중/작은 추가 적중/화면 전체 추가/채점 창 추가/먼 위치/겹침 부족/중복/경합",
              [[a]+[num(c[k][a]["total"][t]) for t in ("tiny","tiny_base","tiny_single","tiny_added",
              "full_added","added","far","off","repeat","competition")] for a in ("H","R","D")])
        line("### 주석 변화에 대한 가상 경보\n")
        row=[]
        for arm in ("H","R","D"):
            for direction,tag in [("in","등장"),("out","소실")]:
                z=m[arm][direction]
                b,d=z["base"],z["new"]
                row.append([arm+" "+tag,num(b["possible"]),f'{b["hit"]:,} → {d["hit"]:,}',
                    f'{b["predicted"]-b["hit"]:,} → {d["predicted"]-d["hit"]:,}',z["gained"],z["lost"],
                    pct(z["loss"]),f'{pct(b["f1"])} → {pct(d["f1"])}'])
        table("방법/정답/적중/오경보/새 적중/기존 적중 상실/상실률/F1",row)
    line("## 사전 판정 B · 카메라별 변화 비용\n")
    row=[]
    for k in SETS:
        for cam,dirs in r["B"]["cameras"][k].items():
            row.append([k+" "+name(cam)]+[t for d in ("in","out") for t in
                      [share(dirs[d]["lost"],dirs[d]["base"]["possible"]),dirs[d]["gained"],dirs[d]["extra_false"]]])
    table("시야/등장 상실·정답/획득/오경보 증감/소실 상실·정답/획득/오경보 증감",row)
    line("## 사후 분석 · 남은 문제\n")
    row=[]
    for k in SETS:
        for arm in ("H","D"):
            q=u[k][arm]
            z=q["stages"]
            row.append([k+" "+arm]+[num(z[f]) for f in ["hit","unseen","score","filter","competition"]]
                       +[share(q["groups_with_hit"],q["groups"])])
    table("자료/끝점 적중/저장 후보 미적중/문턱 미달/추가 제외/배정 경합/한 번 이상 복구한 그룹",row)
    line("한 기회에 끝점은 둘이다. 같은 카메라·날짜·주석 ID를 하나의 그룹으로 묶었다. H의 문턱 전 원시 자료는 없어 동일한 후보 탐색량으로 비교할 수 없다.\n")
    row=[]
    for k in SETS:
        for arm in ("H","D"):
            q=u[k][arm]
            z=q["days"]
            a,b=q["links"]["valid"],q["links"]["invalid"]
            row.append([k+" "+arm,a["runs"],b["runs"],b["longest"],share(b["in_runs_of_4_or_more"],b["links"]),
                        share(z["any_fail"],z["cells"]),share(z["medium_fail"],z["medium_total"])])
    table("자료/적중 연속열/미적중 연속열/최장 미적중/4연속 이상 미적중/날짜별 기준 초과/정답 20건 이상일 때 초과",row)
    line("## 사후 교차 실험 · 같은 사진, 서로 다른 학습 시야\n")
    data = x["data"]
    row=[]
    for key in NAMES:
        if key not in data:
            continue
        t=data[key]["total"]
        m=j["metrics"][key]["link"]
        row.append([NAMES[key],t["hit"],t["pred"],pct(m["precision"]),pct(m["recall"]),pct(m["f1"]),
                share(t["tiny_hit"],t["tiny_neither"]),share(t["hit"]-t["tiny_hit"],t["neither"]-t["tiny_neither"])])
    table("조합/적중/제안/정밀도/재현율/F1/소형 적중·기회/나머지 적중·기회",row)
    line("원본 사진은 1,729장, 공통 기회 1,951건이다. 모든 조합은 동일한 기회에서 비교했다. 확대는 가로 1,750×세로 1,313으로 선형 보간했다.\n")
    row=[]
    for a,t in j["effects"].items():
        m,p=a.split("-")
        s=x["swaps"][a]["all"]
        span=t["leave_one"].values()
        row.append([NAMES[m]+" − "+NAMES[p],delta(t["diff"]),cid(t["ci"]),delta(t["mean_camera"]),
                    f'{t["positive"]}/9',f"{delta(min(span))} ~ {delta(max(span))}",s["retained"],s["gained"],s["lost"]])
    table("비교/F1 차이/날짜 95% 구간/시야 단순평균/양수/시야 하나 제외 범위/유지/획득/상실",row)
    cams=[]
    for cam in sorted(data["H"]["cameras"]):
        row=[name(cam),data["H"]["cameras"][cam]["neither"]]
        for a in ("H","seen","held","seen75","held75"):
            z=data[a]["cameras"][cam]
            row.append(f'{z["hit"]}/{z["pred"]} · {pct(metrics(z)["link"]["f1"])}')
        cams.append(row)
    table("시야/기회/H/학습/미학습/학습 확대/미학습 확대",cams)
    line("각 칸은 적중/제안 · F1이다. 학습 시야는 홀수 O·짝수 D, 미학습 시야는 홀수 D·짝수 O다. 교차 조합은 원인 탐색을 위한 대조이며 배포 시 카메라별로 검출기를 수동 선택하는 규칙이 아니다.\n")
    return ("\n".join(txt).rstrip()+"\n").encode("utf8")


if __name__=="__main__":
    (REPORT/"tables.md").write_bytes(tables())
