"""Generate the RC01 exhibit from integer counts using the LM01 responsive player."""
import json
from settings import HERE,REPORT,get,LM
from decision_rc import pool


def pct(v):
    return f'{100*v:.1f}%' if v is not None else '미정'


def bar(label,a,b,mood='dark'):
    return dict(label=label,value=a/b if b else 0,display=pct(a/b if b else None),
                note=f'{a:,}/{b:,}',mood=mood)


def card(label,title,headline,body,stat,rows=None,axis='추정 위치 F1',note='2×적중 / (기회+제안)',track=None):
    return dict(label=label,title=title,headline=headline,body=body,stat=stat,
                rows=rows,axis=axis,note=note,track=track)


def study():
    t=get('test-results')
    toy=get('demo')
    base=t['pooled']['base']
    bias=t['pooled']['bias']
    scope=base['scope']
    R=base['methods']['R']
    V=base['methods']['V']
    def rowset(q,k='f1',methods=('M','F','R','V')):
        labels={'M':'틈의 중간','F':'고정 간격','R':'간격 추정','V':'다른 줄 대조','F265':'고정 2.65','F285':'고정 2.85'}
        colors={'R':'teal','V':'blue','M':'dark','F':'dark'}
        answer=[]
        for m in methods:
            g=q['methods'][m]
            a,b={'f1':(2*g['hit'],q['scope']['missing']+g['pred']),
                 'p':(g['hit'],g['pred']),'r':(g['hit'],q['scope']['missing']),
                 'lane':(g['lane'],g['pred'])}[k]
            answer.append(bar(labels[m],a,b,colors.get(m,'dark')))
        return answer
    def lanes(kind):
        c=t['pooled'][kind]['methods']
        return [bar('간격 추정',c['R']['lane'],c['R']['pred'],'red'),
                bar('다른 줄 대조',c['V']['lane'],c['V']['pred'],'blue')]
    bykind=[('기본','base'),('윤곽 확대','bias'),('심한 흔들림','severe'),('일부만 관측','sparse')]
    ceiling=t['pooled']['clean']['methods']
    return [
      dict(name='빈틈',options=[
       card('관측','차가 안 보인 곳도 주차면일까?','비어 보이는 이유는 여러 가지다',
            '차가 없거나 관측에서 빠졌을 수 있다. 처음부터 주차면이 아닌 통로일 수도 있다. 네 줄의 차만 보고 이 세 경우를 나눌 수 있을까?',
            '설명용 가상 입력  /  화면에 보인 차 35대',track=toy),
       card('간격 추정','두 차 사이를 몇 칸으로 나눌까?','이웃 차의 간격을 자로 쓴다',
            '같은 줄에서 차 사이의 간격이 몇 배씩 벌어졌는지 본다. 점선 아홉 곳은 위치 후보이지 새로 발견한 차량이 아니다.',
            '합성 반례  /  9곳 중 가운데 4곳은 통로',track=toy),
       card('다른 줄','다른 줄에서도 같은 곳이 비었다면','통로일 가능성을 열어 둔다',
            '충분히 많은 줄에 주변 차가 있지만 같은 열은 줄곧 비었다. 해당 열의 네 점을 보류한다. 모든 줄에서 같은 칸만 비어도 같은 결과가 나온다.',
            '보류는 통로 확정도, 빈자리 확정도 아니다.',track=toy)]),
      dict(name='위치',options=[
       card('개선 폭','규칙적인 간격이 위치 찾기에 도움이 됐다','고정 간격보다 1.73%p 높았다',
            '첫 화면의 윤곽 일부만 남겼다. 참조 칸 중 관측 중심이 없던 곳을 찾아야 한다. 제안을 많이 내서 생기는 오답도 F1에 들어간다.',
            '8월 18편 × 3시점  /  같은 장면의 반복 투영',rowset(base)),
       card('정밀도','후보로 낸 곳 중 몇 곳이 맞았나?','다른 줄과 대조하면 93.49%',
            '고정 간격보다 추정 간격이 앞섰다. 한 칸만 채우는 중간점은 정밀도가 높지만 놓치는 칸도 많다.',
            '통로와 이미 관측한 칸은 오답이다.',rowset(base,'p'),'정밀도','적중 / 제안'),
       card('재현율','찾아야 할 곳의 절반 이상은 놓쳤다','12,918번 중 5,947번 적중',
            '차가 드문 줄, 두 차량 사이가 지나치게 먼 곳, 줄의 양 끝은 추정하기 어렵다. 유보도 분모에 남겼다.',
            '간격 추정 재현율 46.04%',rowset(base,'r'),'재현율','적중 / 기회')]),
      dict(name='크기 오차',options=[
       card('기본','기본 조건에서는 두 고정 눈금도 강했다','고정 눈금 선택에 따라 다르다',
            '차폭에 여유를 둔 2.50과 2.65는 이 주차장에서 비슷했다. 주 비교 대상은 개발 전 정한 2.50이다.',
            '한 곳의 결과만으로 표준 주차 폭을 정할 수 없다.',rowset(base,'f1',('F','F265','F285','R'))),
       card('20% 확대','차가 실제보다 20% 크게 보이면','간격 추정이 19.03%p 앞섰다',
            '차체를 공통 기준으로 삼으면 큰 차가 보일 때 이동 눈금이 짧아진다. 반면 차 사이의 상대 간격으로 빈틈을 나누는 방법은 덜 흔들렸다.',
            '95% 구간 +16.55~+22.01%p  /  시간 묶음 재표집',rowset(bias,'f1',('F','F265','F285','R'))),
       card('세 시점','세 방향 모두 간격 추정이 앞섰다','같은 장소를 돌려 본 결과다',
            '회전과 원근을 바꾼 세 시점에서 확대 조건을 비교했다. 위치와 시간은 공유한다. 독립 주차장 세 곳이나 실제 사진 세 장이 아니다.',
            '확대 조건의 고정 간격 F1은 모두 43% 미만이다.',
            [bar('시점 '+j,2*k['methods']['R']['hit'],k['methods']['R']['pred']+k['scope']['missing'],'teal') for j,k in t['views']['bias'].items()])]),
      dict(name='통로',options=[
       card('기본','주차면 후보가 통로까지 침범했다','주 판정의 허용치는 2%였다',
            '공식 이동 기준선에서 1.5m 이내이고 참조 칸 바깥인 제안을 셌다. 다른 줄과 대조하면 97건 줄지만 맞힌 칸도 233건 줄었다.',
            '172 → 75건  /  재현율 1.80%p 하락',lanes('base'),'통로 근접 비율 · 낮을수록 좋음','근접 / 제안'),
       card('20% 확대','윤곽이 커져도 통로 오판은 남았다','통로 근접 제안 168 → 77건',
            '간격만으로는 통로에 놓인 제안이 여전히 2%를 넘었다. 다른 줄을 함께 보면 절반 넘게 줄일 수 있었다.',
            '주 판정 미달  /  다른 줄 대조는 별도 기준 충족',lanes('bias'),'통로 근접 비율 · 낮을수록 좋음','근접 / 제안'),
       card('전체 윤곽','모든 차량을 보여 줘도 더 어려운 이유','통로 근접 비율 10.86%가 남았다',
            '목표 5,133칸 중 5,130칸에는 처음부터 차량 중심이 없었다. 이 조건에서는 다른 줄을 확인하는 방법도 통로를 자주 놓쳤다.',
            '서로 다른 분모  /  센서가 나빠져야 한다는 뜻이 아님',lanes('clean'),'통로 근접 비율 · 낮을수록 좋음','근접 / 제안')]),
      dict(name='한계',options=[
       card('왜 놓쳤나','원래 차가 없었던 칸은 찾기 어렵다','두 종류의 목표를 나눠 봤다',
            '원본 중심이 있었지만 모의 관측에서는 빠진 기회와 처음부터 중심이 없던 기회의 차이는 크다. 후자가 더 어려웠다.',
            '원본 중심이 없는 칸이 빈 주차면이라는 보장은 없다.',
            [bar('센서 누락',R['hit']-R['natural'],scope['missing']-scope['natural'],'teal'),
             bar('원래 없음',R['natural'],scope['natural'],'red')],'간격 추정 재현율','적중 / 기회'),
       card('관측 수','차가 적으면 줄의 근거도 줄어든다','12% 관측에서는 9.73%만 회수',
            '위치의 빈틈을 찾으려면 줄을 이룰 만큼의 차가 먼저 보여야 한다. 윤곽이 다섯 개뿐인 조건에서는 제안하지 않았다.',
            '화면마다 최소 12개 윤곽이 필요한 선행 보정기를 썼다.',
            [bar(n,t['pooled'][k]['methods']['R']['hit'],t['pooled'][k]['scope']['missing'],'teal') for n,k in bykind],
            '간격 추정 재현율','적중 / 기회'),
       card('판정 폭','칸의 중앙에 더 가까워야 한다면','기본 조건에서 392건이 빠진다',
            '적중 범위를 가로·세로 각각 중앙 절반으로 좁혔다. 실제 주차면 전체를 맞힌 것과 중심 하나를 맞힌 것은 다르다.',
            '지도에는 차체 모양이 아니라 위치 후보만 남긴다.',
            [bar(n,g['strict'],g['pred'],'teal') for n,g in [('고정 간격',base['methods']['F']),('간격 추정',R),('다른 줄 대조',V)]],
            '엄격한 정밀도','중앙 적중 / 제안')]),
      dict(name='결론',options=[
       card('남긴 것','관측과 추정을 따로 남긴다','추가 위치는 차량 수가 아니다',
            '직접 관측과 추정 위치를 함께 채점한 지도 F1이다. 시작 대수나 주차면을 입력하지 않았다. 추정점에 차량이 있다는 뜻은 아니다.',
            '간격 추정은 주 기준 11개 중 9개 충족',
            [bar('직접 관측',2*scope['direct'],scope['input']+scope['cells'])]+[bar(n,2*g['whole'],scope['input']+scope['cells']+g['pred'],m) for n,g,m in [('간격 추정',R,'teal'),('다른 줄 대조',V,'blue')]],
            '전체 지도 F1','2×적중 / 전체 분모'),
       card('다음 검증','통로와 빈 열을 가르는 새로운 단서','한 화면의 모양만으로 부족하다',
            '지금은 다른 줄을 함께 봐도 전체 윤곽에서는 196건이 통로 근처다. 다음에는 실제로 차가 지나간 경로를 별도 증거로 확인해야 한다.',
            '실제 CCTV · 고유 대수 · Jetson은 미검증',
            [bar(n,t['pooled'][k]['methods']['V']['lane'],t['pooled'][k]['methods']['V']['pred'],'red') for n,k in [('기본','base'),('윤곽 확대','bias'),('전체 윤곽','clean')]],
            '다른 줄 대조 · 통로 근접 비율','근접 / 제안')])]


def html():
    s=(LM/'metric.template').read_text('utf8')
    a=s.index('function move(t)')
    b=s.index('function show(i,j)')
    s=s[:a]+(HERE/'animation.js').read_text('utf8')+s[b:]
    a=s.index(" el('foot').textContent=")
    b=s.index(" for(const k of ['ticks'",a)
    s=s[:a]+""" el('foot').textContent=i===0?'설명용 합성 배치입니다. R과 V의 후보는 실제 코드로 계산했습니다.':'공개 DLP 주석을 투영한 모의 관측입니다. 실제 CCTV 검출 결과가 아닙니다.';
"""+s[b:]
    for before,after in [('LM01','RC01'),('같은 거리, 다른 눈금','보이지 않는 위치와 통로'),
                         ('위치와 거리','차량 배열과 통로'),('합성 거리 실험','합성 배치 실험'),
                         ('같은 거리만큼 이동한 두 가상 차와 위치별 거리 눈금','합성 주차 배치와 중앙 통로'),
                         ('합성 경로 재생 위치','합성 배치 재생 위치'),('#1e3050','#132f30'),
                         ('#14223e','#152d2e'),('#1b5eae','#006a63'),('#e2ecfa','#e0f1ea'),('#244e91','#00655e')]:
        s=s.replace(before,after)
    return s.replace('@@DATA@@',json.dumps(study(),ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('</','<\\/'))
