"""Turn measured aggregates and invented trajectory points into an offline exhibit."""
from pathlib import Path
import json
from sources import REPORT, HERE, read
from tables import pct, delta, ci


def display(x):
    return "미정" if x is None else f"{100*x:.1f}%"


def summary(v):
    return f"{v['hit']:,} / {v['pred']:,}"


def bar(label,value,note,mood="dark"):
    return dict(label=label,value=value or 0,display=display(value),note=note,mood=mood)


def row(label,q,mood="dark"):
    return bar(label,q["f1"],summary(q),mood)


def box(label,text,headline,body,stat,rows=None,axis="후진 구간 F1",note="적중 / 제안",track=None):
    return dict(label=label,title=text,headline=headline,body=body,stat=stat,rows=rows,axis=axis,note=note,track=track)


def ratio(a,b):
    return a/b if b else None


def data(folder=REPORT):
    r=read(folder/"test-results.json")
    unit=read(folder/"scale-results.json")
    original=read(folder/"transfer.json")
    actual=read(folder/"scale-site.json")
    toy=read(folder/"toy.json")
    p=r["pooled"]
    x=p["N"]
    main=x["M"]
    views=[]
    views.append(dict(name="궤적 실험실",options=[
      box("되짚기","차가 뒤로 갔을까?","같은 길을 다시 밟을 때",
          "빠르게 전진한 뒤 잠시 멈추고 같은 길을 느리게 되짚는 예시다. 차체가 갑자기 돌아서지 않는다는 가정으로 후진을 추정한다.",
          "합성 궤적 01  /  실제 판독기 M",track=toy[0]),
      box("회전","크게 돌아도 전진일 수 있다","코너와 후진을 구분하려면",
          "출발할 때와 지금의 이동 방향이 달라도, 인접한 두 움직임은 부드럽게 이어질 수 있다. 모델은 차체 방향을 직접 읽지 않는다.",
          "합성 궤적 02  /  실제 판독기 M",track=toy[1]),
      box("같은 점, 다른 앞면","같은 경로에 두 가지 답이 있다","중심점만으로는 모르는 것",
          "위 차는 앞으로, 아래 차는 뒤로 간다고 가정했다. 같은 중심점 열을 넣으면 모델의 답은 똑같다. 이때는 앞면이나 다른 독립 단서가 필요하다.",
          "합성 궤적 03  /  위아래는 같은 입력",track=toy[2])]))
    compare=[]
    for key,label,desc in [("all","전체","8월 12편"),("am","오전","오전 6편"),("pm","오후","오후 6편")]:
        q=x if key=="all" else r["parts"][key]["N"]
        m=q["M"]
        compare.append(box(label,"후진 구간을 얼마나 찾았나",f"{m['n']:,}건 중 {m['hit']:,}건 적중",
          f"{desc}. 복원법 M은 {m['pred']:,}건을 제안해 {m['fp']:,}건이 빗나갔다. 같은 차량의 같은 시각이 겹쳐야 맞힌 것으로 센다.",
          f"M 정밀도 {pct(m['precision'])}  /  재현율 {pct(m['recall'])}",
          [row("복원 M",m,"teal"),row("이웃 T",q["T"]),row("직선 C",q["C"]),row("이웃 + 유보",q["TM"],"blue")]))
    views.append(dict(name="방법 비교",options=compare))
    def rates(labels,values):
        return [bar(label,ratio(h,n),f"{h:,} / {n:,}",tone) for (label,tone),(n,h) in zip(labels,values)]
    hist=main["history"]
    dur=main["duration"]
    views.append(dict(name="오판의 조건",options=[
      box("전진 이력","전진 단서가 없는 경우","앞뒤를 정할 근거가 있나",
          "채점할 때만 기준 차체 방향으로 전진 표본을 찾았다. 전진이 먼저 나온 경우와 나중에 나온 경우, 아예 없었던 경우를 분리했다.",
          "설명용 분류  /  운영 입력으로 쓰지 않음",
          rates([("이전에 전진","teal"),("이후에만","dark"),("전진 없음","red")],
                [hist[k] for k in ("prior","later","none")]),"M 재현율","적중 / 정답"),
      box("지속 시간","짧은 후진을 놓치는가","후진 표본 수로 구분했다",
          "0.2초마다 차체 뒤 방향으로 움직인 표본을 센다. 한 번의 빈칸을 허용한다. 관측이 끊겨 한 구간이 여러 조각으로 나뉘면 중복 제안도 비용이다.",
          "5개 미만인 구간은 주 평가에서 제외",
          rates([("5~10개","red"),("11~25개","dark"),("26개 이상","teal")],
                [dur[k] for k in ("short","mid","long")]),"M 재현율","적중 / 정답"),
      box("연결 정보","누가 어느 차인지 알려 준다면","연결만 바꾼 대조군",
          "N과 K의 관측점은 같다. K는 원래의 차끼리 이어 주고, Q는 잡음과 누락까지 뺐다. 두 조건 모두 실제 카메라에서 얻을 수 있는 입력이 아니다.",
          "시각과 차량이 함께 맞아야 적중",
          [row("익명 연결 N",main,"teal"),row("원래 연결 K",p["K"]["M"]),row("깨끗한 Q",p["Q"]["M"],"blue")])]))
    views.append(dict(name="시점과 시간",options=[
      box("시점","같은 경로를 세 방향에서 보면","기울기가 바뀐 가상 화면",
          "한 날짜의 동일한 경로를 세 방향에서 따로 읽었다. 시야를 바꿔도 입력 누락은 같다. 이 세 결과를 독립 표본처럼 더하지 않는다.",
          "공개 주석을 투영한 예시  /  실제 CCTV 아님",
          [row("기본 시점 N",main,"teal"),row("시점 B",p["B"]["M"]),row("시점 C",p["C"]["M"],"blue")]),
      box("강한 교란","흔들리고 가려지면 어떻게 되나","정지해도 점이 흔들릴 때",
          f"강한 교란에서 정지한 장애 차량에 생긴 오경보는 T {p['S']['T']['fp_class']['static']:,}건, M {p['S']['M']['fp_class']['static']:,}건이다. M이 유보하는 지점을 T에서도 제외해 비교했다.",
          "잡음과 누락을 함께 키운 조건",
          [row("기본 M",main,"teal"),row("교란 M",p["S"]["M"],"red"),
           row("교란 T",p["S"]["T"]),row("교란 T + 유보",p["S"]["TM"],"blue")]),
      box("시간 제한","어디까지 본 뒤에 내린 판단인가","재생과 실시간은 다르다",
          "전체 경로를 보는 M과 달리 W는 2초씩 끊어서 앞 20초와 뒤 0·2·8초만 더 본다. 0초도 지금 묶음이 끝날 때까지 기다린다.",
          "미래 정보와 과거 길이가 함께 달라지는 대조",
          [row("전체 경로",main,"teal")]+[row(f"뒤 {h}초",x["W"+str(h)]) for h in [0,2,8]])]))
    a=original["streams"]
    qe=unit["pooled"]
    views.append(dict(name="좌표 단위",options=[
      box("개발 화면","같은 입력을 작게, 크게 바꿨다","원래 후보 중 몇 개가 남았나",
          f"기존 세 화면에서 상자 중심만 읽었다. 보정 전 {a['center']['proposed']}건 중 좌우 반전은 모두 다시 대응했지만 크기를 바꾸면 후보가 달라졌다. 실제 후진인지 모른다.",
          "실제 장면을 쓰지 않은 검출 기록 집계",
          [bar(label,ratio(a[k]["paired"],a["center"]["proposed"]),f"{a[k]['paired']} / {a['center']['proposed']}",style)
           for k,label,style in (("reflected","좌우 반전","teal"),("half","좌표 ½배","red"),("double","좌표 2배","red"),("foot","하단 중심","dark"))],
          "기본 후보와의 대응률","재대응 / 기본"),
      box("단위 보정","같은 결과가 곧 정답일까","단위 변화는 줄였지만",
          f"처음 10초의 이웃 간격을 맞췄다. 세 화면에서 단위가 바뀌어도 {actual['identical']}/{actual['comparisons']}회는 추적과 부호가 같았다. 보정 뒤 {actual['normalized']}건 중 보정 전과 대응한 것은 {actual['joined']}건이다.",
          "그래프는 공개 주석 평가  /  개발 화면은 미채점",
          [row("원래 M",main),row("½배",qe["NH"]["M"],"red"),row("2배",qe["ND"]["M"],"red"),row("단위 보정 Z",qe["NZ"]["M"],"teal")]),
      box("밀도 교란","첫 장면이 한산하면 어떨까","간격은 차량 크기가 아니다",
          "처음 간격을 계산할 때만 점의 절반을 숨겼다. 이후 판독기는 같은 점을 본다. 좌표 단위를 맞춰도 차량이 보이는 밀도에 따라 기준이 달라질 수 있다.",
          "투영 N  /  간격 계산에만 가한 변화",
          [row("원래 M",main),row("단위 보정 Z",qe["NZ"]["M"],"teal"),row("절반으로 산정",qe["NL"]["M"],"red")])]))
    comp=r["comparison"]["T"]
    v=sum(r["criteria"].values())
    views.append(dict(name="연구 판정",options=[
      box("주 판정","새 방법의 우위를 확인했나","사전 기준 "+("충족" if r["passed"] else "미달"),
          f"M과 이웃 T의 F1 차이는 {delta(comp['delta'])}, 편을 묶어 본 95% 구간은 {ci(comp)}다. 두 비교군 모두에서 5%p 이상 개선하고 하한이 양수여야 했다.",
          f"주 판정 {v} / {len(r['criteria'])}개 조건 충족",
          [row("복원 M",main,"teal"),row("이웃 T",x["T"]),row("직선 C",x["C"])]),
      box("적용 한계","어디까지 말할 수 있나","후진 추정과 실제 기어는 다르다",
          "공개 주차장 주석과 가상 좌표에서 구간을 확인했다. 실제 CCTV의 후진, 차량 신원, 주차와 출차, 시설 전체 대수는 미확인이다. 운영 모델을 바꾸지 않았다.",
          "검증 범위  /  실제 기어 기록 없음",
          [bar("정밀도",main["precision"],summary(main),"teal"),bar("재현율",main["recall"],f"{main['hit']} / {main['n']}","blue"),
           bar("시작 ±1초",ratio(main["onset"]["within_1s"],main["hit"]),f"{main['onset']['within_1s']} / {main['hit']}","dark")],
          "공개 자료 M","해당 / 기준")]))
    return views


def html(folder=REPORT):
    src=(HERE/"player.template").read_text("utf-8")
    return src.replace("@@DATA@@",json.dumps(data(folder),ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("</","<\\/"))


if __name__=="__main__":
    (REPORT/"index.html").write_text(html(),encoding="utf-8",newline="\n")
