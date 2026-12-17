"""Recreate every published comparison and isolate the smaller clock shift."""
from config_tr import OUT,SPLIT,get
from summary_tr import outcome,each
from statistics import median


def fraction(k,n):
    return f'{k}/{n}'


def normal(v):
    near=v['near']
    bad=sum(v[g]['bad'] for g in ('apart','swap','jump'))
    return near['good'],near['n'],bad,near['approved']+bad


def identity(stage):
    group=get(stage+'-evidence')['groups']
    rows=[r for key,r in group.items() if int(key.split('-')[2])<2]
    def totals(j):
        return {k:sum(z[j][k] for z in rows) for k in ('ticks','same','other','clutter','unique')}
    return dict(n=len(rows),early=totals('early'),late=totals('late'),mixed=sum(r['common']>0 for r in rows),
                fresh=sum(r['fresh']>0 for r in rows))


def secondary():
    lines=list(each(get('test-counts')))
    yes=[r for _,_,_,g,r in lines if g=='near' and r['take'][3]]
    distances=[r['mm'] for r in yes]
    moves=[]
    for key,title in [('jump','±6틱'),('small','별도 ±3틱')]:
        bad=[v for _,_,_,g,v in lines if g==key and v['take'][1]]
        toward=lambda time:sum(abs(v['pool'][0]-v[time])<=1 for v in bad)
        left,right=toward('ref'),toward('later')
        moves.append(f'|{title}|{len(bad)}|{left}|{right}|{len(bad)-left-right}|')
    return ['## 사후 분해 · 8월 주 시험','',
            '두 구간을 합친 P에서 잘못 승인한 시계가 어느 구간의 참 시차를 따랐는지 계산했다. '
            '한 틱을 허용해도 겹치지 않는 두 조건이다. 이 결과로 규칙을 바꾸지 않았다.','',
            '|변경|P 오승인|첫 구간에만 맞음|후속에만 맞음|둘 다 아님|','|:--|--:|--:|--:|--:|',*moves,'',
            f"R의 정상 승인 중 시차가 정확한 경우 {sum(v['ref']==v['first'][0] for v in yes)}/{len(yes)}, "
            f"후속에서 선택한 근처 위상이 첫 시차와 다른 경우 {sum(v['confirm'][0]!=v['first'][0] for v in yes)}/{len(yes)}. "
            f"위치 p95의 양방향 최댓값은 {min(distances)}~{max(distances)}mm, "
            f"중앙값 {median(distances):g}mm다. 단위는 개별 조합의 반올림 원장 기준이다.",'']


def tables():
    text=['# TR01 · 집계와 판정 원장','',
        'W는 첫 구간만, P는 두 구간 합산, H는 두 독립 승인, R은 첫 제안의 후속 반증 검사다. '
        '오승인 분모에는 물리적으로 떨어진 화면, 서로 뒤바꾼 구간, ±6틱의 후속 시계 변경을 구분했다. '
        '**±3틱은 별도 시험**이며 전체 승인 정밀도에는 포함하지 않는다.','']
    for stage,title in [('test','주 평가 · DW01 미사용 8월 12편'),('june','기존 오승인 회귀 · 6월 7편'),
                        ('dev','개발 · 6월 4편')]:
        d=get(stage+'-results')
        text+=[f'## {title}','','|방식|정상 적중|정상 오승인|정상 유보|분리 오승인|교환 오승인|±6틱 오승인|맞은 승인 / 승인|별도 ±3틱 오승인|',
               '|:--|--:|--:|--:|--:|--:|--:|--:|--:|']
        for m in 'WPHR':
            v=d['method'][m]
            good,n,bad,issued=normal(v)
            err=lambda g:fraction(v[g]['bad'],v[g]['n'])
            text.append(f"|{m}|{good}/{n}|{v['near']['bad']}|{v['near']['held']}|{err('apart')}|{err('swap')}|"
                        f"{err('jump')}|{good}/{issued}|{err('small')}|")
        text+=['','|편|정상 적중 W|P|H|R|R의 음성 오승인|R 한 편 제외 적중|',
               '|:--|--:|--:|--:|--:|--:|--:|']
        for sn in SPLIT[stage]:
            v=d['per_scene'][str(sn)]
            good,n,bad,issued=normal(v['R'])
            hits='|'.join(fraction(v[m]['near']['good'],n) for m in 'WPHR')
            leave=fraction(d['leave'][str(sn)],d['method']['R']['near']['n']-n) if stage=='test' else '해당 없음'
            text.append(f'|{sn:02d}|{hits}|{bad}/14|{leave}|')
        if stage=='test':
            text+=['','|구간|정상 적중 W|P|H|R|R 음성 오승인|','|:--|--:|--:|--:|--:|--:|']
            for name,block in [('전반 6편','AM'),('후반 6편','PM')]:
                v=d['blocks'][block]
                hits='|'.join(fraction(v[m]['near']['good'],v[m]['near']['n']) for m in 'WPHR')
                text.append(f'|{name}|{hits}|{normal(v["R"])[2]}/84|')
        text+=['','|조건|H·R 동시 승인|H만|R만|둘 다 유보|W 미제안|R 지지 부족|근처 경쟁|순환 경쟁|',
               '|:--|--:|--:|--:|--:|--:|--:|--:|--:|']
        for g,title in [('near','정상'),('apart','분리'),('swap','구간 교환'),('jump','±6틱'),('small','별도 ±3틱')]:
            x=d['comparison'][g]
            f=d['filtering'][g]
            text.append(f"|{title}|{x['both']}|{x['H_only']}|{x['R_only']}|{x['neither']}|{f['not_proposed']}|"
                        f"{f['sparse']}|{f['alternative']}|{f['remote']}|")
        v=d['positive']
        text+=['','정상 입력의 첫 실패 사유: '
                f"공간 {v['geometry']}, 첫 구간 {v['first']}, 후속 지지 부족 {v['sparse']}, "
                f"근처 경쟁 {v['alternative']}, 순환 경쟁 {v['remote']}, 최종 시차 {v['imprecise']}, "
                f"정상 적중 {v['usable']}. 공간 오류를 먼저 세므로 위의 승인 분해와 분류 순서가 다르다.",'']
        pair=identity(stage)
        text+=['|R이 승인한 정상 쌍의 근거|지지 시각|같은 원본|다른 차량|가짜 중심 포함|',
               '|:--|--:|--:|--:|--:|']
        for g,title in [('early','첫 구간'),('late','후속 구간')]:
            r=pair[g]
            text.append(f"|{title}|{r['ticks']}|{r['same']}|{r['other']}|{r['clutter']}|")
        text+=['',f"후속에 새로운 원본 차량으로 확인된 지지가 있는 쌍 {pair['fresh']}/{pair['n']}, "
                f"이전 원본 차량이 다시 지지한 쌍 {pair['mixed']}/{pair['n']}. 두 조건은 겹칠 수 있다.",'',
                ' · '.join(f'[{text1}]({stage}-{key}.json)' for text1,key in
                [('지문','seal'),('판정 원장','counts'),('합계','results'),('별도 계산','audit'),
                 ('사후 근거','evidence')]),'']
    text+=secondary()
    text+=['## 채택 기준','','|사전 조건|결과|','|:--|:--|']
    gates=outcome(get('june-results'),get('test-results'))
    for k,label in [('coverage','정상 적중 ≥50%'),('keep','W 적중 ≥70% 보존'),('precision','승인 중 적중 ≥95%'),
                    ('apart','공간 분리 오승인 0'),('swap','구간 교환 오승인 0'),('jump','±6틱 오승인 0'),
                    ('reduction','P 대비 음성 오승인 ≥80% 감소'),('leave','한 편 제외 적중 ≥40%'),
                    ('regression','기존 6월 오승인 두 건 보류')]:
        text.append(f"|{label}|{'충족' if gates[k] else '미달'}|")
    text+=['','수치는 편과 배치의 조합이다. 한 시야의 여러 시간 대조를 독립적인 시설 표본처럼 해석하지 않는다.',
           '원장의 필드·단위는 [검산 안내](validation.md)에서 확인할 수 있다.','']
    return '\n'.join(text)


if __name__=='__main__':
    (OUT/'tables.md').write_text(tables(),encoding='utf8',newline='\n')
