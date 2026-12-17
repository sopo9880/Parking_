"""All tables are derived from integer aggregates. No per-track data."""
from judge import TEST, DEV, aggregate, metrics
from sources import read, REPORT


def pct(v):
    return "미정" if v is None else f"{100*v:.2f}%"


def delta(v):
    return "미정" if v is None else f"{100*v:+.2f}%p"


def ci(d):
    return f"{delta(d['lo'])} ~ {delta(d['hi'])}"


def sep(rows,heads,names=1):
    return ["|"+"|".join(heads)+"|","|"+"|".join([":--"]*names+["--:"]*(len(heads)-names))+"|",
            *["|"+"|".join(map(str,row))+"|" for row in rows],""]


def rank(data,order):
    rows=[]
    for m in order:
        q=data[m]
        rows.append([m,q["hit"],q["pred"],q["n"],q["fp"],q["miss"],pct(q["precision"]),
                  pct(q["recall"]),pct(q["f1"]),pct(q["strict_f1"])])
    return sep(rows,["방법","적중","제안","정답","오경보","누락","정밀도","재현율","F1","0.50 F1"])


def build(test,results,units,dev):
    p=results["pooled"]
    order="F C T A U M T8 TM".split()
    lines=["# MS01 · 계산표","","[결론](README.md) · [판정 근거](validation.md) · [실행 방법](../../motion_sign/README.md)",
           "","표의 0.50 F1은 차량과 시각이 함께 같은 표본의 교집합/합집합 기준을 0.30에서 0.50으로 올린 경우다. 방법 C(양 끝 직선)와 시점 C를 구분한다. 반올림 전 값으로 판정했다.","",
           "## 주 조건 N · 8월 12편","",*rank(p["N"],order+["W0","W2","W8"]),
           "F: 전진 가정, C: 직선, T: 이웃 속도 방향, A: 첫 구간 단서만, U: 유보 없음, M: 전체 구간+유보. T8: 짧은 이동 보류, TM: M과 같은 유보. W0·2·8: 2초 단위로 나눈 뒤 각 묶음 이후 0·2·8초만 더 본다.","",
           "### M과 다른 방법의 F1 차이","",
           "값이 양수면 M 우세다. 20,000회는 편 단위, 729회는 오전·오후 안에서 목록상 이웃한 편을 둘씩 묶어 재표집한 전수 조합이다. 한 편 제외 열은 12번의 최솟값과 최댓값이다.",""]
    pairs=[]
    for m,d in results["comparison"].items():
        pairs.append([m,delta(d["delta"]),ci(d),ci(results["blocks"][m]),
                      delta(d["min_loo"])+" ~ "+delta(d["max_loo"]),d["wins"],d["ties"]])
    lines+=sep(pairs,["비교 대상","차이","편 95%","두 편 95%","한 편 제외","M 우세","동률"])
    lines+=["### 12편의 편차","","편 번호는 공개 자료다. 서로 다른 날이 아니라 모두 같은 날의 기록이다.",""]
    rows=[]
    for i in TEST:
        r=test[str(i)]["N"]
        m=r["findings"]["M"]
        def get(k):
            q=r["findings"][k]
            return pct(metrics(q["hit"],q["pred"],r["n"])["f1"])
        rows.append([i,r["cars"],r["obstacles"],r["frames"],r["switches"],r["n"],m["hit"],m["pred"],
                     pct(metrics(m["hit"],m["pred"],r["n"])["precision"]),get("M"),get("T"),get("C")])
    lines+=sep(rows,["번호","동적 차량원","고정 차량원","시각","오연결","정답","M 적중","M 제안","M 정밀도","M F1","T F1","C F1"])
    lines+=["차량원은 해당 편의 원본 주석 객체 수다. 동적 차량원은 움직인 적 있는 주석이며, 모든 순간에 움직였다는 뜻은 아니다. 편 사이에 같은 차량이 반복될 수 있다.",""]
    for label,title in [("am","오전 6편"),("pm","오후 6편")]:
        lines+=["### "+title,"",*rank(results["parts"][label]["N"],["C","T","M"])]
    lines+=["## 다른 시점·교란·연결 정보","","N과 K는 같은 관측점이다. Q는 누락과 잡음이 없다. K·Q에는 원래 연결을 제공했다. S에서는 잡음과 공백을 키웠다. B·C는 다른 사선 시점이다. 서로 같은 차량에서 나온 조건이므로 합산하지 않는다.",""]
    rows=[]
    for s in ["N","K","Q","B","C","S"]:
        r=p[s]["M"]
        rows.append([s,f'{r["observations"]:,}',r["tracks"],r["links"],r["switches"],
                     r["missed_observations"],r["mixed"],r["hit"],r["pred"],pct(r["f1"]),pct(p[s]["T"]["f1"])])
    lines+=sep(rows,["시점","관측점","추적선","연결","오연결","후진 표본 누락","혼합 ID 제안","M 적중","M 제안","M F1","T F1"])
    lines+=["### 강한 교란 S","",*rank(p["S"],order),
            "### 표본 기준 · M","","5개 미만으로 짧은 움직임도 포함했다. 후진 표본의 부재·정지 분류·유보·전진·후진은 합이 기준 후진 표본 수다. 표본과 구간의 분모는 다르다.",""]
    rows=[]
    for arm in ["N","K","Q","B","C","S"]:
        r=p[arm]["M"]
        rows.append([arm,r["rev"],r["missed_observations"],r["suppressed"],r["withheld"],r["false_forward"],
                     r["samples"]["hit"],r["point_score"]["pred"],pct(r["point_score"]["f1"])])
    lines+=sep(rows,["시점","기준 후진","부재","정지 등","유보","전진","후진 적중","후진 제안","표본 F1"])
    lines+=["### 오경보 분해","","한 제안에 여러 ID가 섞였으면 먼저 혼합, 다음은 고정 차량, 다음은 기준 후진 표본 포함, 전진 표본 포함, 나머지 순이다. 후진 표본 일부가 있어도 긴 구간을 쪼개거나 5개 미만의 짧은 움직임만 짚었으면 오경보일 수 있다.",""]
    lines+=sep([[a,m,p[a][m]["fp"],*[p[a][m]["fp_class"][f] for f in ("identity","static","fragment","forward","other")]]
                for a in ["N","S"] for m in ["M","T","T8","TM","U"]],
               ["시점","방법","미적중","혼합","고정","일부 후진","전진","기타"],2)
    lines+=["### 어떤 후진을 놓쳤나","","각 칸은 해당 기준으로 나눈 정답 중 맞힌 구간 수다. 서로 다른 기준끼리 합하지 않는다. ‘앞서’는 해당 구간의 시작 전 전진 표본이 하나라도 있었을 때다. 전진은 평가용 주석의 판정이며 운영 입력이 아니다.",""]
    for key,title,names in [("history","전진 단서",{"prior":"앞서 있음","later":"이후만 있음","none":"전혀 없음"}),
                            ("duration","구간 크기",{"short":"5~10개","mid":"11~25개","long":"26개 이상"}),
                            ("by_source","근거 상태",{"whole":"단일 추적선","split":"추적선 분리","missing":"관측 5개 미만"})]:
        def entry(r,k):
            n,h=r[key][k]
            return f"{h}/{n} ({pct(h/n if n else None)})"
        lines+=sep([[title,a,m,*[entry(p[a][m],k) for k in names]] for a in ["N","S"] for m in ["M","T"]],
                   ["분류","시점","방법",*names.values()],3)
    lines+=["## 좌표 단위 보조 실험","","각 변화는 같은 조건의 원래 M과 비교했다. Z: 첫 10초의 이웃 간격을 이용한 단위 보정, H·D: 보정 없는 ½배·2배, L: 초기 간격을 계산할 때만 관측을 절반으로 줄였다. 단위 보정 방법을 실제 차 크기 측정으로 해석하지 않는다.",""]
    rows=[]
    for arm in ("NH","ND","NZ","NL","BZ","CZ","SZ"):
        r=units["pooled"][arm]["M"];d=units["changes"][arm]
        rows.append([arm,r["hit"],r["pred"],r["n"],pct(r["precision"]),pct(r["recall"]),pct(r["f1"]),
                     pct(units["pooled"][arm]["T"]["f1"]),delta(d["delta"]),ci(d)])
    lines+=sep(rows,["조건","M 적중","M 제안","정답","정밀도","재현율","M F1","T F1","M 차이","편 95%"])
    lines+=["## 6월 4편 · 개발용","","설정 선택에 사용했다. 8월 결과에 합산하지 않는다.","",
            *rank(dev["pooled"]["N"],order+["W0","W2","W8"])]
    return "\n".join(lines).rstrip()+"\n"


def text(folder=REPORT):
    return build(*(read(folder/f) for f in ["test-counts.json","test-results.json","scale-results.json","dev-results.json"]))


if __name__=="__main__":
    print(text(),end="")
