"""Build all numeric charts from frozen public aggregate counts, not actual trajectories."""
import json
from config_at import HERE,LM,get
from exhibit_rc import card,bar


def study():
    toy=get('demo')
    test=get('test-results')
    second=get('repeat-results')
    expo=get('test-audit')['exposure']['base_120']
    future=get('test-forward')['counts']
    a=test['pooled']['base_120']
    z=second['pooled']['clean_120']
    v,h=z['positions']['V'],z['positions']['H']
    june=test['pooled']['clean_120']['positions']
    v0,h0=june['V'],june['H']
    road=a['routes']
    k,t,j=road['K'],road['T'],road['J']
    g=a['scope']
    total=g['road']
    passed=sum(test['main'].values())
    other=sum(second['secondary'].values())
    arms={'K':'짧은 이동','T':'통과 구간','D':'반대편 연결','J':'옆으로 이동'}
    colors={'K':'dark','T':'teal','D':'blue','J':'red','R':'dark','V':'blue','H':'teal'}
    def marks(r,c,modes='KTDJ'):
        return [bar(arms[m],r['routes'][m][c],r['scope'][c],colors[m]) for m in modes]
    def position(r,field):
        def one(m,n):
            q=r['positions'][m]
            if field=='keep':
                return bar(n,q['hit'],r['positions']['V']['hit'],colors[m])
            return bar(n,q['lane'],q['pred'],colors[m])
        return [one(m,n) for m,n in [('R','간격 추정'),('V','다른 줄 대조'),('H','통과까지 대조')] if field!='keep' or m!='R']
    def windows(r,field='road'):
        return [bar(str(sec)+'초',r['pooled']['base_'+str(sec)]['routes']['T'][field],
                    r['pooled']['base_'+str(sec)]['scope'][field],'blue' if sec==30 else 'teal') for sec in (30,120)]
    road_axis=('기준선 적중률','적중 / 전체')
    lane_axis=('통로 근접 비율 · 낮을수록 좋음','근접 / 제안')
    return [
      dict(name='두 경로',options=[
        card('관측','지나간 곳은 모두 통로일까?','주차하는 차도 흔적을 남긴다',
             '한 대는 가로질러 가고 다른 한 대는 칸에 들어가 멈춘다. 단순히 차가 지나간 곳을 모두 통로로 표시하면 어떤 문제가 생길까?',
             '가상 15초  /  차 두 대의 중심을 관측',track=toy),
        card('짧은 이동','단순한 이동 판정은 정차점도 덮었다','정차점 근처에서도 차는 움직였다',
             '움직인 곳에 같은 폭의 원을 그려 합쳤다. 가로 방향 38곳은 모두 찾았지만 주차한 지점까지 통행 근거가 있다고 표시했다.',
             '주황 점  /  최종 판정을 경로와 함께 표시',track=toy),
        card('통과 구간','양쪽으로 계속 나아갔는지 확인한다','정차점은 빠지고 양 끝도 빠졌다',
             '어느 지점의 앞뒤로 충분히 길고 곧은 이동이 있는지 확인한다. 정차점은 남기지 않았지만 길 양 끝도 찾지 못했다. 남지 않은 곳은 모름이다.',
             '합성 사례  /  통과 판정 32곳, 미확인 6곳',track=toy)]),
      dict(name='기준선',options=[
        card('전체','공개 주차장에서는 얼마나 찾았나',f"통과 구간이 덮은 비율 {100*t['coverage']:.2f}%",
             '공개 수치 주석 7편을 세 방향으로 투영했다. 120초 안에 사용하지 않은 길까지 기준선 전체를 분모에 넣었다. 실제 CCTV를 분석한 값은 아니다.',
             f"조회점 {total:,}회  /  시점별로 따로 판단",marks(a,'road','KTD'),*road_axis),
        card('시점','카메라 방향을 바꿔도 같은가','같은 일곱 장면의 세 투영이다',
             '판독기에 주차장 지도와 카메라 위치를 주지 않았다. 화면마다 따로 눈금을 추정했다. 세 투영을 합쳐 차량의 위치나 수를 계산한 것은 아니다.',
             '같은 시간과 장소  /  별개 주차장 세 곳이 아님',
             [bar('시점 '+m,r['routes']['T']['road'],r['scope']['road'],'teal') for m,r in test['views'].items()],*road_axis),
        card('위치 대조','흔적만 옆으로 옮겨도 잘 맞을까?',f"실제 위치와 대조의 차이 {100*(t['coverage']-j['coverage']):+.2f}%p",
             '통과 방향에 수직으로 근거점을 5단위씩 옮겼다. 점의 수와 판정 반경은 그대로다. 위치를 잘못 연결하고도 생기는 일치를 확인했다.',
             '통과 위치와 옆으로 옮긴 위치를 비교',marks(a,'road','TJ'),*road_axis)]),
      dict(name='주차 칸',options=[
        card('침범','통행 흔적이 주차 칸에 들어갔나?',f"칸 중심 침범 {k['cell']:,} → {t['cell']:,}건",
             '같은 폭으로 통로를 표시해도 짧은 한 번의 이동과 길게 이어지는 통과는 다른 결과를 낸다. 주차 칸 중심에서 통행을 주장한 빈도를 셌다.',
             '전체 주차 칸 침범 기준  /  1% 이하',marks(a,'cell','KTD'),'침범률 · 낮을수록 좋음','침범 / 칸'),
        card('중심 없음','처음에 차량 중심이 없던 칸은?','낮은 침범률을 따로 확인한다',
             '주차한 차가 많으면 차가 지나다닐 수 없는 곳이 늘어난다. 시작 시각의 전체 주석에 차량 중심이 없던 칸만 다시 비교했다.',
             '원래 중심이 없더라도 빈자리라고 확정하지 않음',marks(a,'empty','KTD'),'침범률 · 낮을수록 좋음','침범 / 기회'),
        card('폭 대조','양방향 통과 사이를 채우면?',f"기준선 {road['D']['road']-t['road']:+,}회, 칸 침범 {road['D']['cell']-t['cell']:+,}회",
             '나란히 반대 방향으로 움직인 두 추적이 가까우면 그 가운데도 통행 근거로 추가했다. 원래 통과만으로도 덮은 곳이라면 추가 효과가 작다.',
             '같은 시간에 같은 쌍이 마주쳤다는 뜻은 아님',marks(a,'road','TD'),*road_axis)]),
      dict(name='시간',options=[
        card('30초와 120초','어느 정도 기다려야 길이 드러날까?','시간이 짧으면 통과 근거도 적다',
             '시작이 같은 기록에서 앞 30초와 앞 120초를 따로 잘라 계산했다. 나중에 보인 이동을 앞선 판정에 넣지 않았다.',
             '관측 시간  /  처리 속도 실측과는 다름',windows(test),*road_axis),
        card('통행 기회','차가 다니지 않은 길도 있었다',f"전체 {total:,}회 중 {expo['exposed']:,}회에 주행 근접 기록",
             '판독을 마친 뒤에 원래 차량의 이동 기록을 대조했다. 움직이는 중심이 기준선에서 2m 안을 지나간 경우다. 이 부분만 보면 결과가 달라진다.',
             '부분 집계는 전체 기준을 대신하지 않는다',
             [bar('전체',t['road'],total),bar('근접 기록 있음',expo['T_exposed'],expo['exposed'],'teal')],
             '통과 구간의 적중률','적중 / 조회'),
        card('윤곽 교란','시작할 때의 눈금이 달라지면','움직임은 같고 거리의 기준이 바뀐다',
             '첫 시각에 일부 차량의 지면 윤곽을 주거나 전부 주거나 20% 확대했다. 움직이는 중심은 세 조건 모두 같은 값을 썼다.',
             '추정한 눈금의 오차가 판정 폭에도 영향을 준다',
             [bar(n,test['pooled'][m+'_120']['routes']['T']['road'],total,'teal') for m,n in [('base','기본'),('clean','전체 윤곽'),('bias','20% 확대')]],*road_axis)]),
      dict(name='후보 유보',options=[
        card('8월 재시험','통로에 놓인 주차 후보를 걸러낼까?',f"남은 근접 오류 {v['lane']} → {h['lane']}건",
             '이전 연구에서 모든 차량 윤곽을 줘도 통로 근처에 주차 위치를 잘못 제안했다. 같은 18편에서 통과 흔적과 겹친 후보만 보류했다.',
             '참조 칸 밖, 이동 기준선에서 1.50m 안인 제안',position(z,'lane'),*lane_axis),
        card('보존','올바른 후보까지 버린 건 아닐까?',f"맞힌 위치 {v['hit']:,}건 중 {h['hit']:,}건 유지",
             '통로 오류만 따지면 모든 제안을 보류하는 방법이 가장 좋다. 그래서 이전에 맞혔던 위치를 98% 이상 보존하는지 함께 판정했다.',
             '직접 관측한 차량은 모두 남겨 두었다',position(z,'keep'),'기존 적중 보존율','남은 적중 / 기존 적중'),
        card('6월 비교','같은 방법이 6월에도 통할까?',f"맞힌 위치 {v0['hit']}건 중 {h0['hit']}건만 유지",
             f"주 검증 7편에 전체 윤곽을 줬다. 근접 오류는 {v0['lane']}건에서 {h0['lane']}건으로 줄었지만, 올바른 위치는 {100*h0['hit']/v0['hit']:.1f}%만 남았다. 8월의 보존 기준에는 못 미친다.",
             '6월은 비교용  /  8월 보존 기준은 98% 이상',
             position(test['pooled']['clean_120'],'lane'),*lane_axis)]),
      dict(name='결론',options=[
        card('판정','사전 기준을 각각 적용했다',f"주 평가 {passed}/8  ·  별도 평가 {other}/3",
             '기준선 적중과 주차 칸 침범은 6월 7편에서 평가했다. 주차 후보를 보류하는 별도 판단은 8월 18편에서 검증했다. 한쪽으로 다른 쪽의 실패를 대체하지 않았다.',
             '모든 항목을 충족해야 해당 판정 통과',
             [bar('주 평가',passed,8,'teal' if passed==8 else 'red'),bar('별도 평가',other,3,'teal' if other==3 else 'red')],
             '사전 조건 충족 비율','충족 / 조건'),
        card('이후 120초','나중에만 지나간 길은 거의 놓쳤다','앞 120초에 만든 지도를 고정했다',
             '이후 120초에 차가 접근한 지점 중 통과 흔적으로 미리 표시해 둔 곳을 셌다. 처음과 나중에 모두 쓴 길과 나중에만 쓴 길의 차이는 크다.',
             '같은 주차장  /  실제 현장과 Jetson은 미검증',
             [bar('모두',future['T_matched'],future['future'],'teal'),bar('두 구간 모두',future['T_again'],future['again'],'blue'),
              bar('나중에만',future['T_new'],future['new'],'red')],'다음 구간 근접과 일치','일치 / 근접')])]


def html():
    s=(LM/'metric.template').read_text('utf8')
    a=s.index('function move(t)')
    b=s.index('function show(i,j)')
    s=s[:a]+(HERE/'animation.js').read_text('utf8')+s[b:]
    a=s.index(" el('foot').textContent=")
    b=s.index(" for(const k of ['ticks'",a)
    s=s[:a]+""" el('foot').textContent=i===0?'설명용으로 만든 두 경로에 실제 알고리즘을 적용했습니다. 점은 15초 전체의 결과입니다.':i===5&&j===1?'6월 주 검증 자료의 기본 윤곽 조건입니다. 두 번째 구간의 차량별 경로를 예측한 것이 아닙니다.':'공개 DLP 수치 주석에서 만든 모의 관측입니다. 실제 CCTV 검출 결과가 아닙니다.';
"""+s[b:]
    for before,after in [('LM01','AT01'),('같은 거리, 다른 눈금','주행 흔적과 주차 후보'),
                         ('위치와 거리','이동과 공간'),('합성 거리 실험','가상의 두 경로'),
                         ('같은 거리만큼 이동한 두 가상 차와 위치별 거리 눈금','직진 차량과 정차 차량의 합성 경로'),
                         ('#14223e','#12293c'),('#1b5eae','#185585'),
                         ('#e2ecfa','#dfedf7'),('#244e91','#1c4766')]:
        s=s.replace(before,after)
    return s.replace('@@DATA@@',json.dumps(study(),ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('</','<\\/'))
