"""Generate the entire comparison appendix from anonymized integer summaries."""
from data_lm import read,REPORT,TEST,DEV
from decision import GROUPS,MAIN,metric,behavior,ratio


def pct(v):
    if v is not None and 0<v<0.00005:
        return f"{v*100:.6f}%"
    return "미정" if v is None else f"{v*100:.2f}%"


def pp(v):
    return "미정" if v is None else f"{v*100:+.2f}%p"


def interval(v):
    return f"{pp(v['lo'])} ~ {pp(v['hi'])}"


def band(v):
    if v is None:
        return "미정"
    return "≥100%" if v>=1 else f"{100*v:.1f}~{100*v+.5:.1f}%"


def grid(headers,rows,fixed=1):
    h=headers.split()
    assert all(len(r)==len(h) for r in rows)
    return ["|"+"|".join(h)+"|","|"+"|".join([":--"]*fixed+["--:"]*(len(h)-fixed))+"|",
            *["|"+"|".join(map(str,row))+"|" for row in rows],""]


def compare(e):
    return [pp(e["delta"]),interval(e),pp(e["min_loo"]),pp(e["max_loo"]),
            e["wins"],e["ties"],e["valid"]]


def scores(k,q):
    return [k,q["hit"],q["pred"],q["n"],q["extra"],q["miss"],pct(q["precision"]),pct(q["recall"]),
            pct(q["f1"]),pct(q["strict"]),q["ambiguous"]]


def geom(k,q):
    return [k,q["hit"],q["n"],q["finite"],pct(q["rate"]),pct(q["tight_rate"]),
            pct(q["large_rate"]),band(q["p50"]),band(q["p90"])]


def text(folder=REPORT):
    report=read(folder/"test-results.json")
    counts=read(folder/"test-counts.json")
    pins=read(folder/"test-seal.json")
    pooled=report["pooled"]
    g=pooled["geometry"]
    ab=pooled["action"]
    by=report["by_view"]
    head="조건 ±20%적중 관측 유효 적중률 ±10% >50% 중앙값 90백분위"
    action="방법 적중 제안 기준 오경보 누락 정밀도 재현율 F1 엄격F1 애매표본"
    cmp="비교군 차이 95%구간 한편제외최소 최대 우세 동률 유효재표집"
    names=[("Z","이웃"),("S","면적"),("A","선형"),("P","원근"),("G","원래 투영"),
           ("D","위치 교환"),("C","깨끗한 윤곽"),("L","12% 관측"),
           ("H","왼쪽만 관측"),("E","큰 오차"),("B","20% 확대"),("F","5개만")]
    keys=[m for m,_ in names]
    lines=["# LM01 · 측정표","",
      "[해석](README.md) · [수치 검산](validation.md) · [계산 코드](../../local_metric/README.md) · [사전 기준](../../local_metric/PROTOCOL_ko.md)","",
      "## 한 차량의 2초 변위","",
      "기회는 처음에 없던 차량의 실제 1m 이상 변위, 관측은 양 끝을 모두 본 경우다. 궤적은 한 번 이상 관측한 신규 주석 차량이다. 한 편 안에서는 세 시점을 중복해 세지 않는다. 세 시점의 누락은 같다. P의 분모는 관측 수의 3배다. 지표별로 같은 편의 결과를 함께 재표집한다.",""]
    rows=[]
    for i in TEST:
        v=counts[str(i)]
        s=v["N"]["scope"]
        x=[metric([v[t]["distances"][k]["new"] for t in MAIN]) for k in ("P","A","S")]
        n=pins["scenes"][str(i)]["views"]["N"]["marks"]
        rows.append([i,n["clean"],n["base"],s["tracks"],s["opportunities"],s["eligible"],
                     x[0]["hit"],x[0]["n"],*[pct(j["rate"]) for j in x]])
    lines+=grid("편 첫차량 첫윤곽 궤적 기회 관측 P적중 P분모 P A S",rows)
    lines+=["## 거리 조건 전체","",
      "±20%와 ±10%의 분모는 관측 전체다. 변환 실패도 분모에 남는다. >50%는 큰 오차를 낸 유효 결과 수를 모든 관측으로 나눈 값이므로 유보가 많을 때 주의한다. 중앙값·90백분위는 유효 오차만의 순서통계량을 0.5%p 단위 [하한, 상한) 구간으로 표시한다. G는 알려진 변환이지만 중심점에는 잡음이 있다.",""]
    lines+=grid(head,[geom(k+" "+label,g[k]["new"]) for k,label in names])
    lines+=["### P − 각 비교군 · 같은 편, 같은 시점","","원근 P의 ±20% 적중률에서 각 비교군을 뺀 값이다. 주 비교는 S와 A이며 다른 비교는 원인 확인용이다. 우세·동률은 편 수다. 한 편 제외 열은 뺄 편을 바꾼 여섯 번의 범위다.",""]
    lines+=grid(cmp,[[k,*compare(report["delta"][k])] for k in keys if k!="P"])
    lines+=["### 시점별 거리 적중률","","N·B·C가 주 시험이다. X는 B의 추가 회전과 비등방 변형이며 주 판정에서 뺀다. B 시점과 B 조건(윤곽 20% 확대)은 다른 뜻이다.",""]
    lines+=grid("시점 관측 "+" ".join(keys),[[v,by[v]["geometry"]["P"]["new"]["n"],
                *[pct(by[v]["geometry"][k]["new"]["rate"]) for k in keys]] for v in "NBCX"])
    lines+=["### 무엇을 재는가","","위의 세 시점을 합산했다. 가로와 세로는 관측의 이동이 더 큰 축이다. 연결 일치는 양 끝의 자동 추적 번호가 같다는 뜻일 뿐 중간의 신원까지 증명하지 않는다.",""]
    rows=[]
    for k,title in [("new","신규"),("linked","양 끝 연결 일치"),("initial","첫 시각 존재"),
                    ("near","1~3m 미만"),("medium","3~10m 미만"),("far","10m 이상"),
                    ("horizontal","가로 우세"),("vertical","세로 우세")]:
        q=g["P"][k]
        rows.append([title,q["n"],q["hit"],q["finite"],*[pct(g[m][k]["rate"]) for m in ("P","A","S","Z","G")]])
    lines+=grid("구분 관측 P적중 P유효 P A S Z G",rows)
    extra=read(folder/"sensitivity.json")
    full=sum(x["scope"]["before"] for x in extra["scenes"].values())
    seen=report["scope"]["tracks"]
    split=extra["joint"]
    lines+=["### 설명용 분해 · 반복 차량과 중심점 흔들림","",
      "[개발 후에 추가한 설명용 절차](../../local_metric/DIAGNOSTIC_ko.md)다. 주 판정에 합치지 않는다. "+
      f"실제 1m 이상 변위가 있었던 궤적 {full}개 중 관측도 가능한 궤적은 {seen}개다. 관측된 각 궤적을 같은 비중으로 본 평균과, 변위에 같은 비중을 준 주 지표를 비교한다.","",
      f"같은 시점·차량·시각에서 P와 A가 모두 성공한 경우는 {split['both']}건, P만 성공은 {split['P']}건, A만 성공은 {split['A']}건, 모두 실패는 {split['neither']}건이다.","",
      "과소·과대는 상대오차가 20%를 넘은 건수다. 중심 무교란은 같은 변환·같은 관측 기회에서 가상 센서가 양 끝 중심을 정확히 읽었다고 가정한 비율이다. 회복과 손실은 그때 실패에서 성공으로, 성공에서 실패로 바뀐 건수다. 모서리 교란 자체는 제거하지 않았다.",""]
    rows=[]
    for k in ("P","A","S","G","L","H","B","E"):
        z=extra["counts"][k]["new"]
        rows.append([k,pct(g[k]["new"]["rate"]),pct(extra["macro"][k]),z["low"],z["high"],
                    z["unavailable"],pct(ratio(z["exact"],z["n"])),z["recovered"],z["lost"]])
    lines+=grid("방법 변위평균 궤적평균 과소 과대 유보 중심무교란 회복 손실",rows)
    rows=[]
    for k in ("near","medium","far"):
        z=extra["counts"]["P"][k]
        rows.append([k,z["n"],z["hit"],z["exact"],z["recovered"],z["lost"],z["low"],z["high"]])
    lines+=grid("P·거리 관측 적중 중심무교란적중 회복 손실 과소 과대",rows)
    lines+=["### 정지 대조","","정지 장애 차량에서 양 끝이 관측된 같은 2초 간격을 사용했다. 0.8m 이상 움직인 것처럼 계산된 횟수다. 2초 동안 초당 0.4m에 해당하며, 주행 판독기의 후진 오경보 수가 아니다.",""]
    lines+=grid("조건 관측 유효 0.8m이상 관측대비",[[k,g[k]["static"]["n"],g[k]["static"]["finite"],
               g[k]["static"]["large"],pct(g[k]["static"]["large_rate"])] for k in keys])
    lines+=["### 사후 분석 · 추정 범위의 한계","",
      "같은 시점·편의 첫 윤곽으로 정규화한 뒤 가상 투영의 정확한 역변환과 추정 변환의 원근 계수를 비교했다. 두 성분 중 절댓값이 큰 쪽의 범위다. 제한 밖은 필요한 값이 0.55를 넘는 편 수다. 한도 도달은 추정치가 그 경계에 0.000001 이내로 접근한 편 수다. 중앙 상대오차는 두 계수 벡터 차이의 길이를 실제 계수 벡터의 길이로 나눈 비율이다. 거리 오차가 아니다.",""]
    limits=read(folder/"limits.json")["conditions"]
    rows=[]
    for m in "PC":
        for v in "NBCX":
            a=limits[m][v]
            rows.append([m,v,a["scenes"],f'{a["low"]:.3f}',f'{a["high"]:.3f}',a["outside"],
                         a["bound"],pct(a["median_error"])])
    lines+=grid("윤곽 시점 편수 필요최소 필요최대 제한밖 한도도달 중앙상대오차",rows,2)
    lines+=["[사후 분석 코드](../../local_metric/limits_lm.py) · [집계](limits.json) · 한도 변경이나 재최적화는 하지 않았다.",""]
    lines+=["## 후진 구간 · 거리와 별도 판정","",
      "세 시점을 합친 판독 기회다. 기준 구간과 제안 구간의 시각·차량 교집합/합집합 0.30 이상으로 일대일 대응한다. 엄격 F1은 0.50으로 다시 대응했다. 애매 표본은 후진으로 판독했지만 기준이 속도·방향·경계 때문에 애매했던 표본 수다. 표본과 구간은 단위가 다르다.",""]
    order=[m+"_"+k for k in ("T","M","T8") for m in ("raw","Z","S","A","P","G")]
    lines+=grid(action,[scores(k,ab[k]) for k in order])
    lines+=["### 같은 판독기에서 P의 F1 − 비교군","","주 비교는 P_T − raw_T다. 방법 자체를 바꾸면서 생긴 차이는 표에 넣지 않는다. 시점은 묶은 채 오전과 오후를 따로 복원추출했다.",""]
    lines+=grid(cmp,[[k,*compare(report["action_delta"][k])] for k in order if not k.startswith("P_")])
    lines+=["### 시점과 편별 변화","","각 행에서 양쪽 방법은 같은 자동 추적선으로 시작한다. X는 주 시험에서 제외한다.",""]
    rows=[]
    for v in "NBCX":
        r=by[v]["action"]
        rows.append([v,r["P_T"]["n"],*[pct(r[k]["f1"]) for k in ("raw_T","A_T","P_T","G_T","raw_M","P_M")]])
    for i in TEST:
        data=[counts[str(i)][t] for t in MAIN]
        rows.append([str(i)+" · 세 시점",behavior(data,"P_T")["n"],
                     *[pct(behavior(data,k)["f1"]) for k in ("raw_T","A_T","P_T","G_T","raw_M","P_M")]])
    lines+=grid("시점·편 기준 raw_T A_T P_T G_T raw_M P_M",rows)
    return "\n".join(lines).rstrip()+"\n"


if __name__=="__main__":
    print(text(),end="")
