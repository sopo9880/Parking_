"""Offline Korean storyboard; no script requests or individual vehicle traces."""
import json
from data_lm import HERE,REPORT,read


def pct(x):
    return f"{x*100:.1f}%" if x is not None else "미정"


def delta(x):
    return f"{x*100:+.2f}%p" if x is not None else "미정"


def card(label,title,headline,body,stat,rows=None,axis="거리 ±20% 안",note="적중 / 관측",track=None):
    return dict(label=label,title=title,headline=headline,body=body,stat=stat,
                rows=rows,axis=axis,note=note,track=track)


def bar(label,scalar,num,den,mood="dark"):
    return dict(label=label,value=scalar or 0,display=pct(scalar),note=f"{num} / {den}",mood=mood)


def geo(label,row,mood="dark",tight=False):
    x=row["tight" if tight else "hit"]
    v=row["tight_rate" if tight else "rate"]
    return bar(label,v,x,row["n"],mood)


def action(label,row,mood="dark"):
    return bar(label,row["f1"],row["hit"],row["pred"],mood)


def page(name,*options):
    return dict(name=name,options=list(options))


def data(folder=REPORT):
    demos=read(folder/"demo.json")
    d=demos["mild"]
    r=read(folder/"test-results.json")
    v=r["by_view"]
    scope=r["scope"]
    g=r["pooled"]["geometry"]
    main=g["P"]["new"]
    lead=r["delta"]["A"]
    short=r["action_delta"]["raw_T"]
    act=r["pooled"]["action"]
    p=act["P_T"]
    base=act["raw_T"]
    criteria=r["decision"]
    def rows(items,tight=False):
        return [geo(name,g[key]["new"],mood,tight) for name,key,mood in items]
    methods=(("이웃 Z","Z","dark"),("면적 S","S","blue"),("선형 A","A","dark"),("원근 P","P","teal"))
    def segment(fields):
        return [geo(label,g["P"][key],mood) for label,key,mood in fields]
    def sign_rows(terms):
        return [action(label,act[m],mood) for label,m,mood in terms]
    def verdict(x):
        return "충족" if x else "미달"
    return [
      page("거리 실험실",
          card("같은 눈금","같은 8m, 다른 두 숫자","먼 차가 덜 움직였을까?",
             "두 차가 같은 거리를 달린다. 그런데 화면 아래쪽 차가 더 길게 움직인다. 모든 위치에 같은 환산값을 쓰면 둘을 다 맞힐 수 없다.",
             "합성 도형  /  눈금 하나로 계산",track=d[0]),
          card("원근 보정","위치에 따라 눈금을 바꾸면","첫 장면의 차체를 자로 쓴다",
             "앞뒤가 표시되지 않은 네 모서리에서 길이·폭·직각 단서를 얻는다. 차량 크기가 일정한 이 이상적 예시에서는 두 차 모두 8m로 돌아온다.",
             "합성 도형  /  실제 추정기 P",track=d[1]),
          card("크기 편향","모든 차를 크게 읽었다면","둘이 같아도 정답은 아니다",
             "첫 장면의 윤곽을 20% 크게 만들었다. 실제 8m는 그대로인데 두 거리 모두 약 6.67m가 됐다. 일정한 편향은 일관된 오답을 만든다.",
             "합성 도형  /  같은 8m 변위",track=d[2])),
      page("거리 검증",
          card("주 지표","처음에 없던 차의 이동 거리",f"원근 P의 성공률 {pct(main['rate'])}",
             f"처음 장면에 없던 {scope['tracks']}개 차량 궤적에서 2초 간격으로 거리를 쟀다. 실제 1m 이상인 변위를 대상으로, 상대오차 20% 안에 들어간 횟수다.",
             f"{scope['eligible']:,}개 변위  ×  같은 움직임의 3개 시점",rows(methods)),
          card("더 엄격하게","거리 오차를 10%만 허용하면","같은 이동, 더 좁은 허용 범위",
             "20% 안에 들어도 더 정밀한 공간 기록에는 부족할 수 있다. 같은 변위를 다시 세되, 처음 정해 둔 주 판정을 바꾸지 않는다.",
             "보조 분석  /  분모와 예측은 동일",rows(methods,True),"거리 ±10% 안"),
          card("원근의 몫","위치와 윤곽을 뒤섞어 보니","윤곽이 있던 곳도 단서다",
             "D는 첫 윤곽의 형태는 남기고 위치만 교환했다. G는 가상 카메라의 계산식을 그대로 풀어 준 참고값이다. G에도 중심점 흔들림이 남는다.",
             "G는 실제로 제공되는 정보가 아님",
             rows([("원근 P","P","teal"),("위치 교환 D","D","red"),("선형 A","A","dark"),("정답 투영 G","G","blue")]))),
      page("모서리 조건",
          card("보이는 수","기준이 되는 차가 드물다면","보이는 양과 분포를 분리했다",
             "처음 보인 차 중 45%를 남긴 설정과 12%만 남긴 설정을 비교했다. 넓게 흩어진 차가 12대 미만이면 거리를 유보하고 적중으로 세지 않는다.",
             "F의 0%는 전부 유보한 결과",
             rows([("오차 제거 C","C","blue"),("기본 P","P","teal"),("드문 L","L","dark"),("단 5대 F","F","red")])) ,
          card("측정 실수","흩어진 오차와 크기 편향","크기를 크게 읽는 오차가 더 크다",
             "E에서는 모서리 좌표의 흔들림과 긴 변의 뒤바뀜을 늘렸다. B에서는 모든 윤곽을 20% 크게 읽었다. 어느 쪽도 실제 현장 오차를 측정한 값은 아니다.",
             "같은 중심점  /  B는 윤곽 20% 확대",
             rows([("기본 P","P","teal"),("강한 오차 E","E","dark"),("크기 편향 B","B","red")])),
          card("한쪽만","화면 왼쪽에만 단서가 있다면","한쪽 단서로 전체 복원",
             "H는 첫 화면에서 왼쪽 절반에 해당하는 윤곽만 남긴다. 평가 대상은 줄이지 않는다. 시야 한쪽만 보고 보이지 않는 쪽도 맞힐 수 있다고 가정하지 않는다.",
             "중심 가로 좌표의 중앙값으로 분리",
             rows([("기본 P","P","teal"),("한쪽 H","H","red"),("드문 L","L","dark")]))),
      page("거리와 시점",
          card("거리별","짧은 이동에도 쓸 수 있을까?","1m의 20%는 20cm",
             "두 중심점이 비슷하게 흔들려도 짧은 거리에서 상대오차는 크다. 세 구간을 합치면 첫 장면에 없던 차량의 전체 평가가 된다.",
             "원근 P  /  실제 거리로 나눈 평가용 구간",
             segment([("1~3m 미만","near","red"),("3~10m 미만","medium","dark"),("10m 이상","far","teal")])) ,
          card("축과 시각","처음에 봤던 차도 맞을까?","평가 대상을 바꿔 본 결과",
             "가로와 세로는 변위가 더 긴 영상 축이다. 처음부터 있던 차는 그 형태가 보정에 쓰였을 수 있어 주 평가에서 제외했다.",
             "처음에 있던 차는 별도 분모",
             segment([("가로 우세","horizontal","dark"),("세로 우세","vertical","blue"),("새로 등장","new","teal"),("처음부터","initial","dark")])) ,
          card("시점별","다른 각도에서도 유지되나","세 시점은 같은 주행이다",
             "N·B·C는 서로 다른 각도에서 같은 차량을 본 모의 관측이다. X는 B를 추가로 회전·변형한 별도 대조다. 실제 세 카메라를 맞춘 것이 아니다.",
             "원근 P  /  X는 주 판정에서 제외",
             [geo("시점 "+k,v[k]["geometry"]["P"]["new"],"blue" if k=="X" else "teal") for k in "NBCX"])),
      page("행동 판독",
          card("후진","거리 개선이 후진까지 이어지나","같은 추적선에서 비교했다",
             "위치를 보정한 뒤 이전 연구의 판독기 T를 그대로 적용했다. 추적선은 모두 같은 자동 연결이다. 처음에 있던 차량을 포함해 후진 구간 전체를 다시 센다.",
             f"원근 P와 원래 화소의 차이  {delta(short['delta'])}",
             sign_rows([("원래 T","raw_T","dark"),("선형 A","A_T","blue"),("원근 P","P_T","teal"),("정답 투영","G_T","dark")]),
             "후진 구간 F1","적중 / 제안"),
          card("판독 비용","맞힌 비율과 놓친 양","정밀도와 재현율은 다르다",
             f"원래 화소의 오경보는 {base['extra']}건, 누락은 {base['miss']}건이다. 원근 P에서 오경보는 {p['extra']}건, 누락은 {p['miss']}건이었다. 각 방법이 제안한 횟수와 기준 횟수는 다르다.",
             "전체 기회는 같은 세 시점에서 합산",
             [bar(label,a[k],a["hit"],a["pred" if k=="precision" else "n"],m) for label,a,k,m in
               [("원래 정밀도",base,"precision","dark"),("P 정밀도",p,"precision","teal"),
                ("원래 재현율",base,"recall","dark"),("P 재현율",p,"recall","teal")]],
             "후진 판독 T","적중 / 분모"),
          card("다른 판독기","후진 판독법을 달리한다면","전진과 후진은 또 다른 문제",
             "이웃한 이동 방향을 보는 T, 전체 궤적과 유보를 쓰는 M에 같은 거리 보정을 적용했다. 이 수치는 저장된 궤적 전체를 본 사후 판독 결과다.",
             "T와 M은 모두 MS01의 설정 유지",
             sign_rows([("원래 T","raw_T","dark"),("보정 T","P_T","teal"),
                        ("원래 M","raw_M","dark"),("보정 M","P_M","blue")]),"후진 구간 F1","적중 / 제안")),
      page("결론",
          card("거리 판정","위치별 거리 복원은 어땠나","거리 기준 "+verdict(criteria["geometric"]),
             f"P와 선형 A의 차이는 {delta(lead['delta'])}다. 6편을 오전·오후로 나눈 729가지 복원추출에서 95% 구간은 {delta(lead['lo'])}~{delta(lead['hi'])}였다.",
             f"사전 조건 {sum(criteria['primary'].values())} / {len(criteria['primary'])}개 충족",
             rows(methods)),
          card("적용 한계","거리와 행동을 따로 판정했다","후진 연결 기준 "+verdict(criteria["transfer"]),
             "첫 모서리는 공개 수치 주석으로 만든 가상 단서다. 현장 검출 정확도, 실제 기어, 세 카메라의 위치 대응과 고유 대수는 확인하지 않았다. 운영에는 반영하지 않았다.",
             "한 장소 · 다른 날짜  /  새 현장은 미확인",
             sign_rows([("원래 T","raw_T","dark"),("원근 P","P_T","teal"),("정답 투영","G_T","blue")]),
             "후진 구간 F1","적중 / 제안"))]


def html(folder=REPORT):
    template=(HERE/"metric.template").read_text(encoding="utf-8")
    return template.replace("@@DATA@@",json.dumps(data(folder),ensure_ascii=False,allow_nan=False,
                                                    separators=(",",":")).replace("</","<\\/"))
