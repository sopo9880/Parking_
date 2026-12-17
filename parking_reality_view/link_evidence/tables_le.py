"""Human-readable tables from aggregate counters only; works with the standard library."""
import argparse
import json
from pathlib import Path

from stats_le import REPORT, values, METHODS

BASE = Path(__file__).resolve().parent
SITES = {'X':'CNR 주 평가', 'U':'UFPR05 전이', 'C1':'CNR 1번 대조'}
SOURCE = {'cnr':'CNR', 'ufpr05':'UFPR05', 'pucpr':'PUCPR', 'ufpr04':'UFPR04'}
DIRECTIONS = {'in':'등장', 'out':'소실'}
COMPARE = ('K','N','S','P')
FOLLOW = ('P','H','A','D','J')
TRANSFER = ('P','H','W','L')


def get(name):
    return json.loads((REPORT/(name+'.json')).read_bytes())


def pct(v, places=2):
    return '미정' if v is None else f'{100*v:.{places}f}%'


def rate(v, n):
    return pct(v/n if n else None)


def bits(c, m, op=None):
    info = values(c, m, op)
    return [info[k] for k in ('hit','pred','gt')] + [pct(info[k]) for k in ('precision','recall','f1')]


def equal(c, t):
    return f'{c:,}/{t:,} ({rate(c,t)})'


def interval(ci):
    return f"{100*ci['low']:+.2f} ~ {100*ci['high']:+.2f}"


def make():
    diagnostic = get('diagnosis')
    main = get('counts')
    performance = get('results')
    witness = get('witness')['rows']
    transfer = get('transfer')
    text = []
    def write(message):
        text.append(message)
        text.append('')
    def table(columns, rows):
        def unit(row):
            assert len(row) == len(columns)
            return '| ' + ' | '.join(map(str, row)) + ' |'
        text.append(unit(columns))
        text.append(unit([':--'] + ['--:']*(len(columns)-1)))
        text.extend(unit(row) for row in rows)
        text.append('')
    def title(name):
        return name.replace('cnr-camera-', 'CNR ').upper()
    counts = ['적중','제안','기회','정밀도','재현율','F1']
    write('# LE01 · 수치 부록')
    write('[요약](README.md) · [해석과 한계](validation.md) · [공개 검산](../../link_evidence/README.md)')
    write('단위는 주석 또는 검출의 반복 관측 건수다. 미정은 분모 0이다. 창 안에 없는 검출은 복구와 방향별 경보에서 서로 다르게 집계될 수 있다. 소형·인접·노출 증가 집합은 서로 겹칠 수 있다.')
    write('## 1. 기존 5,750쌍의 연결 진단')
    write('한쪽 이상 위치를 잃은 3개 열과 양쪽 적중을 더하면 동일 ID 수다. 양쪽 적중에서 실제 연결을 빼면 양 끝을 모두 알고도 놓친 경우다.')
    lines = []
    for name, data in [('전체',diagnostic['total']), *diagnostic['groups'].items(), *diagnostic['cameras'].items()]:
        if name in diagnostic['groups'] and name != 'cnr' and data is diagnostic['groups'][name]:
            continue
        z = data['all']
        lines.append([title(name), data['main']['pairs'], data['main']['skip'],
                      *[z[n] for n in ('same','old_only','now_only','neither','both','hit')],
                      rate(z['hit'],z['both']),rate(z['hit'],z['same'])])
    table(['카메라','유효','제외','동일 ID','직전만','현재만','양쪽 누락','양쪽 적중','연결','양쪽 중','전체 중'], lines)
    lines = []
    for name, data in [('전체',diagnostic['total']), *diagnostic['groups'].items()]:
        for s, ko in [('all','전체'),('small','소형'),('regular','나머지'),('near','인접'),
                      ('isolated','비인접'),('reveal','노출 증가')]:
            z = data[s]
            lines.append([title(name)+' · '+ko, z['same'],z['same']-z['both'],z['broken'],z['wrong'],
                          z['unknown'],z['ambiguous'],z['old_free']+z['now_free'],
                          z['old_covered']+z['now_covered']])
    table(['집합','동일 ID','위치 실패','미연결','다른 ID','상대 미판정','후보 경합¹','한쪽 기회','직접 투영 적합'], lines)
    write('¹ 후보 경합은 적중 가능 상대가 여럿인 행·열과 관련한 정답이다. 오연결 하위 집합과 달리 중복 집계할 수 있다. 직접 투영 적합은 이미 같은 ID임을 알 때의 개수다. 다음 실험의 질문 필터를 통과하는 수와 다르다.')
    table(['자료','검출 공백','위치 편차','배정 경합','연결 제안','적중','다른 ID','미판정','거짓 등장/쌍','거짓 소실/쌍'],
          [[title(k),*[v['all'][n] for n in ('no_box','low_overlap','conflict')],
            *[v['main'][n] for n in ('proposed','correct','different','unresolved')],
            *[round((v['main'][op+'_pred']-v['main'][op+'_hit'])/v['main']['pairs'],4) for op in DIRECTIONS]]
           for k,v in [('전체',diagnostic['total']),*diagnostic['groups'].items()]])
    write('검출 공백은 최대 IoU <0.10, 위치 편차는 0.10 이상 0.50 미만이다. 이 세 열만 양 끝을 따로 센다. 배정 경합은 0.50 이상 상대가 있지만 일대일로 차지하지 못한 경우다.')
    write('## 2. 한쪽 기회에서의 복구')
    write('K는 모두 유지, N은 밝기 상관, S는 반대편 한 장, P는 두 패치다. 정밀도에는 출발 위치를 확인할 수 없었던 제안도 포함했다.')
    table(['자료','방법',*counts,'출발 미적중','다른 시점에 ID 없음','상대 위치 편차','중복·창 밖'],
          [[g,a,*bits(main['total'][g],a),*[main['total'][g][a+'_'+k] for k in
            ('bad_anchor','changed','misplaced')],main['total'][g][a+'_outside']+main['total'][g][a+'_redundant']]
           for g in SITES for a in COMPARE])
    table(['자료','쌍','동일 ID','기존 연결','양쪽 누락','한쪽 기회','가능한 적중¹','P 적중','소형','인접','노출 증가'],
          [[g,*[r[k] for k in ('pairs','same','existing','both_missing','gt','reachable','P_hit')],
             *[equal(r['P_'+s],r[s]) for s in ('small','near','reveal')]] for g,r in main['total'].items()])
    write('¹ 모든 적격 질문을 유지하더라도 위치 기준까지 만족할 수 있는 수. 일반 검출기의 상한이 아니다.')
    write('### 카메라별 P · X')
    table(['카메라','쌍',*counts,'출발 미적중','소형','인접','거짓 등장/쌍','거짓 소실/쌍'],
          [[title(k),v['pairs'],*bits(v,'P'),v['P_bad_anchor'],equal(v['P_small'],v['small']),
            equal(v['P_near'],v['near']),*[round(values(v,'P',op)['fp_per_pair'],3) for op in DIRECTIONS]]
             for k,v in main['cameras']['X'].items()])
    write('## 3. 변화 후보에서 제외했을 경우')
    table(['자료','방향','방법','적중','제안','정답','정밀도','재현율','F1','거짓','누락','거짓/쌍'],
          [[g,d,m,*bits(main['total'][g],m,op),*[round(values(main['total'][g],m,op)[k],4)
            for k in ('fp','fn','fp_per_pair')]]
           for g in SITES for op,d in DIRECTIONS.items() for m in METHODS])
    write('### X 날짜별 차이의 95% 구간')
    table(['비교','F1 차이 (%p)','유효 재표집 수'],
          [[{'in':'등장 P−B','out':'소실 P−B'}.get(k,'복구 '+k),interval(v),v['n']] for k,v in performance['ci'].items()])
    table(['X 제외 카메라','P 정밀도','복구 P−N','복구 P−S','등장 P−B','소실 P−B'],
          [[title(k),pct(v['precision']),*[f"{100*x:+.2f}%p" for x in
           (v['delta']['N'],v['delta']['S'],v['event_delta']['in'],v['event_delta']['out'])]]
           for k,v in performance['leave_one_out'].items()])
    write('## 4. 세 사진의 과거 단서 · 탐색')
    table(['자료','세 장 묶음','방법',*counts,'출발 미적중','ID 소실','기타'],
          [[g,v['history_pairs'],a,*bits(v,a,'history'),*[v[a+'_history_'+n] for n in ('bad','stale','other')]]
           for g,v in main['total'].items() for a in COMPARE])
    write('ID 소실은 나중 두 사진 중 적어도 한 장의 주석에서 기존 ID가 사라진 경우다. 실제 출차를 관찰한 것이 아니다.')
    write('## 5. H 지지 조건 · 사후 탐색')
    write('H는 상대편만 지지하는 별도 검출기다. A·D·J는 P가 유지한 곳 중 출발·상대·양쪽 지지가 있는 위치다.')
    table(['자료','방법',*counts,'출발 미적중','ID 없음','등장 F1','소실 F1','소형 적중/기회'],
          [[g,m,*bits(v,m),v[m+'_bad_anchor'],v[m+'_changed'],
            *[pct(values(v,m,op)['f1']) for op in DIRECTIONS],equal(v[m+'_small'],v['small'])]
           for g,v in witness.items() for m in FOLLOW])
    write('## 6. L 결합식 · 설계에 쓴 사진에서 전이 대조')
    write('W는 P 또는 H다. L은 H 또는 출발 지지까지 있는 P다. 이 표의 H와 L도 차량이 실제로 같은지 확인하지 않는다.')
    table(['자료','방법',*counts,'출발 미적중','소형','인접','노출 증가','등장 F1','소실 F1'],
          [[title(g),m,*bits(v,m),v[m+'_bad_anchor'],*[equal(v[m+'_'+s],v[s])
            for s in ('small','near','reveal')],*[pct(values(v,m,op)['f1']) for op in DIRECTIONS]]
           for g,v in transfer['total'].items() for m in TRANSFER])
    table(['자료','L−P (%p)','L−H (%p)','L−W (%p)','유효 횟수¹','등장 재현율 손실','소실 재현율 손실'],
          [[title(g),*[interval(transfer['ci'][g][a]) for a in ('P','H','W')],transfer['ci'][g]['P']['n'],
             *[f"{100*(v['B_'+op+'_hit']-v['L_'+op+'_hit'])/v[op+'_gt']:.2f}%p" for op in DIRECTIONS]]
           for g,v in transfer['total'].items()])
    write('¹ 날짜 묶음 20,000회 중 두 방법의 F1이 모두 정의된 비교만 포함한다. 각 행에서 세 비교의 유효 횟수가 같다.')
    table(['카메라','유효','제외','한쪽 기회','P F1','H F1','W F1','L F1','L 정밀도','L 재현율'],
          [[title(g),v['pairs'],v['skip'],v['gt'],*[pct(values(v,m)['f1']) for m in TRANSFER],
             pct(values(v,'L')['precision']),pct(values(v,'L')['recall'])]
           for g,v in transfer['cameras'].items()])
    return '\n'.join(text)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--write', action='store_true')
    target = REPORT / 'tables.md'
    buf = make().encode('utf8')
    if parser.parse_args().write:
        target.write_bytes(buf)
    if target.read_bytes() != buf:
        raise ValueError('tables disagree')
    print('all tables match')
