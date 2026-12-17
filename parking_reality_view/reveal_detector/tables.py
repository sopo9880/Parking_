"""Generate the public Korean numerical appendix from redacted totals only."""
from pathlib import Path
import json
from measures import f1,precision,delta,tiny,ratio

HOME=Path(__file__).resolve().parent.parent/'reports'/'reveal-detector'
LABEL={'pucpr':'PUCPR','ufpr05':'UFPR05','ufpr04':'UFPR04','cnr':'CNR'}
OP={'in':'등장','out':'소실'}


def raw(file):
    return json.loads((HOME/(file+'.json')).read_bytes())


def pct(v):
    return '해당 없음' if v is None else f'{v*100:.2f}'


def gain(v):
    return f'{v*100:+.2f}'


def score(r,key):
    return pct(f1(r[key]))


def pair(r,key):
    return f'{r[key+"_hit"]:,}/{r[key+"_gt"]:,}'


def metrics(row):
    return [row['gt'],row['pred'],row['hit'],pct(precision(row)),pct(ratio(row['hit'],row['gt'])),
            pct(f1(row)),pct(f1(row,'tight'))]


def number(x):
    return f'{x:,}' if isinstance(x,int) else x


def report():
    body=[]
    add=body.append
    def table(header,rows):
        def line(row):
            return '| '+' | '.join(str(number(v)) for v in row)+' |'
        add(line(header))
        add('| :--- |'+(' ---: |'*(len(header)-1)))
        for row in rows:
            if len(row)!=len(header):
                raise ValueError((row,header))
            add(line(row))
        add('')
    m=raw('metrics')
    x=raw('exchange')
    fail=raw('failure')
    n=raw('challenge')
    g=m['groups']
    add('# SR01 · 수치 부록\n')
    add('[결론](README.md) · [방법·실패 분석](validation.md) · [재생성 코드](../../reveal_detector/tables.py)\n')
    add('건수는 위치별 사례 수다. 차량 한 대가 여러 번 포함될 수 있다. 비율은 %, 차이는 %p다. 버림 없이 계산한 뒤 두 자리에서 반올림했다. F1과 적중은 기본 IoU 0.50, F1@75는 0.75 기준이다.\n')
    add('## 본편 · 시점과 분할\n')
    table(['자료','평가 쌍','같은 날 묶음','유효 ID 쌍','제외한 쌍','현재 주석 위치'],
          [[v,g[k]['counts']['pairs'],len(m['day_totals'][k]),g[k]['counts']['valid'],
            g[k]['counts']['id_skipped'],g[k]['loc']['I']['gt']] for k,v in LABEL.items()])
    for op,t in OP.items():
        add('## '+t+' · 두 장을 비교하는 방법\n')
        add('B는 상자, C는 색차 추가, R은 보정 전 시간형, T는 보정 후 시간형, S는 공간형, N은 시간형에 같은 장을 반복한 대조다. N은 제안이 없어 정밀도를 계산하지 않는다.\n')
        table(['자료','B','C','R','T','S','N','T−B','T−C'],
              [[v,*[score(g[k][op],a) for a in ('B','C','R','T','S','N')],
                *[gain(delta(g[k][op],'T',a)) for a in 'BC']] for k,v in LABEL.items()])
        table(['자료와 방법','정답','제안','적중','정밀도','재현율','F1','F1@75'],
              [[v+' '+a,*metrics(g[k][op][a])] for k,v in LABEL.items() for a in 'BCTR'])
        table(['자료','차이','하한 2.5%','상한 97.5%','유효 재표집'],
              [[v,'T−'+a,gain(c['lower']),gain(c['upper']),c['valid']] for k,v in LABEL.items()
               for a,c in m['ci'][k][op].items()])
    add('## 등장 · 어떤 위치를 맞혔나\n')
    add('교체 근사와 나머지는 전체 정답을 나눈다. 소형과 인접은 중첩 가능한 별도 분류다. 뒤의 세 열은 오경보 건수다. 잔존 ID 위치와 겹치면 먼저 그 열에 배정했다.\n')
    table(['자료와 방법','교체 근사','나머지','소형','인접','잔존 ID','중복','기타'],
          [[v+' '+a,*(pair(r,k) for k in ('replacement','open','tiny','adjacent')),
            r['false_persistent'],r['duplicate'],r['other']]
           for key,v in LABEL.items() for a in 'BCT' for r in [g[key]['in'][a]]])
    add('## 전체 위치 · 한 장에서 무엇을 더 찾았나\n')
    add('H와 I는 서로 다른 검출기다. J와 P는 각각 공간형과 시간형의 전체 중심 단독 출력, L과 A는 I에 각각 J와 P를 보강했다.\n')
    table(['자료와 방법','정답','제안','적중','정밀도','재현율','F1','F1@75'],
          [[v+' '+a,*metrics(g[k]['loc'][a])] for k,v in LABEL.items() for a in 'HIJPLA'])
    table(['자료와 방법','소형 적중/전체','소형 재현율','대비 I','전체 정밀도 차이','제안 증가','적중 순증','H·I 모두 미탐 중 보강'],
          [[v+' '+a,pair(r,'tiny'),pct(tiny(r)),gain(tiny(r)-tiny(i)),
            gain(precision(r)-precision(i)),r.get('add',0),r.get('gain',0),r.get('in_both_blind',0)]
           for k,v in LABEL.items() for a in 'ILA' for i,r in [(g[k]['loc']['I'],g[k]['loc'][a])]])
    add('노출 증가는 이전 장의 상자 겹침과 현 주석 면적 증가로 만든 대리 지표다. 새 ID 소형은 모든 위치 출력으로 검사한 현재 장의 소형 신규 ID다. 변화 출력만을 채점한 위의 등장 표와 다르다.\n')
    table(['자료와 방법','노출 증가','소형 노출 증가','새 ID','새 ID 소형','인접 위치'],
          [[v+' '+a,*(pair(g[k]['loc'][a],key) for key in
              ('reveal','reveal_tiny','fresh','fresh_tiny','adjacent'))]
           for k,v in LABEL.items() for a in 'ILA'])
    add('## 같은 사진의 가림 띠 · 4그룹 각 96장\n')
    add('아래는 등장으로 표시한 상자 수 / 해당 주석 수다. 차량 교체는 없었다. 겹침은 가림 띠가 상자 너비에서 차지하는 비율이다.\n')
    table(['자료와 방법','95% 이상','그중 소형','25~95% 미만','0 초과 25% 미만','겹침 0'],
          [[v+' '+a,*(pair(m['stress'][k][a],field) for field in
              ('hidden','hidden_tiny','partial','edge','untouched'))]
           for k,v in LABEL.items() for a in 'BCT'])
    add('## CNR의 날짜를 바꾼 후속 SR01-X\n')
    add('교체는 소실 ID와 등장 ID의 두 상자를 순서대로 모두 맞혀야 한다. C2는 양쪽의 색차, T1은 한쪽 이상이 지지, X는 양쪽 시간형이 모두 지지하는 조건이다. 등장·소실에서 Y는 개별 방향의 지지만 요구한다.\n')
    table(['시점과 방법','정답','제안','적중','정밀도','재현율','F1','F1@75'],
          [[v+' '+a,*metrics(x['total'][k][a])] for k,v in {'swap':'교체',**OP}.items()
           for a in (['C2','T1','X'] if k=='swap' else 'BCTYX')])
    table(['날짜 묶음','정답','X 제안','X 적중','X 정밀도','X 재현율','X F1','X F1@75'],
          [[label,*metrics(x['subsets'][k]['swap']['X'])] for k,label in
           [('first','첫 2일 · 2~9번'),('last','마지막 8일 · 1~9번')]])
    add('본편과 X는 서로 다른 사진이다. 아래 왼쪽은 본편의 등장, 오른쪽은 후속의 등장이다. 마지막 열은 해당 카메라를 제외한 후속 전체의 X와 B 차이다.\n')
    table(['카메라','본편 B','본편 C','본편 T','후속 B','후속 C','후속 X','제외 시 X−B'],
          [[cam[-1],*[score(m['camera'][cam]['in'],a) for a in 'BCT'],
            *[score(v['in'],a) for a in 'BCX'],gain(x['leave_one_gain'][cam])]
           for cam,v in x['cameras'].items()])
    add('## X의 교체 실패 분석\n')
    add('상한은 모든 기하 대응을 정답에 유리하게 고를 때 가능한 일대일 적중 수다. 실제 X 적중이 아니다.\n')
    table(['카메라','정답','제안','적중','적중 상한','오경보','같은 ID와 겹침','미탐','양쪽 무응답'],
          [[cam[-1],c['gt'],c['pred'],c['hit'],c['max_linked'],c['pred']-c['hit'],
            v['false'].get('same_id',0),c['gt']-c['hit'],v['miss'].get('silent',0)]
           for cam,v in fail['cameras'].items() for c in [v['counts']]])
    add('## 차량을 바꾸지 않은 합성 변형 대조 SR01-N\n')
    add('9개 카메라에서 12장씩 골라 각 사진에 조건 5개를 적용했다. 기하 대응에서 남는 두 방향의 수와 교체 수를 분리했다. 괄호는 그 교체 오경보가 한 번 이상 난 사진 수다.\n')
    table(['조건','사진','기하 쌍','B 등장','B 소실','C2 교체','T1 교체','X 교체'],
          [[label,v['n'],v['linked'],v['B_in'],v['B_out'],
            *(f"{v[a]} ({v[a+'_frames']})" for a in ('C2','T1','X'))]
           for k,label in [('same','원본 반복'),('dim','30% 어둡게'),('bright','30% 밝게'),
                ('shade','가운데 1/3 그늘'),('shift','오른쪽 2화소')] for v in [n['total'][k]]])
    add('## 연구 PC · 반복 개발 영상의 출력 수\n')
    add('현재 검출은 관측 위치 후보이며 나머지는 추정이다. 같은 차량의 반복과 서로 다른 화면의 중복을 제거하지 않았다. 실측 차량 수가 아니다.\n')
    table(['패널','입력','유효 간격','현재 검출','등장','소실','추가 위치'],
          [[str(i+1),r['frames'],r['intervals'],r['observed'],r['appearance'],
            r['disappearance'],r['supplemental']] for i,r in enumerate(raw('runtime')['panels'])])
    return ('\n'.join(body).strip()+'\n').encode('utf8')


if __name__=='__main__':
    import sys
    target=HOME/'tables.md'
    if sys.argv[1:]==['--write']:
        target.write_bytes(report())
    if target.read_bytes()!=report():
        raise ValueError('table mismatch')
    print('tables OK')
