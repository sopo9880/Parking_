"""Rebuild the published tables from aggregate data only, standard library."""
from config_dw import OUT, SPLIT, get


def tables():
    parts=['# DW01 · 공개 수치표','',
           '기본 배치는 두 투영 구성, 협폭은 별도 한 구성이다. 같은 편을 투영해 만든 반복 시험이다. '
           'G는 정차 정합을 통과하면 승인, W는 이동까지 일치하면 승인, Z는 W에서 시차만 0으로 바꾼 대조다. '
           '시간 음성은 나중 시각의 이동을 재생했다. 공간과 시간의 위험 승인은 각각 전부 오답이다.','']
    for stage,label in zip(SPLIT,['개발 4편','6월 주 평가 7편','8월 날짜 이동 6편']):
        r=get(stage+'-results')
        parts+=['## '+label,'',
                '|배치|방식|적중 / 양성|양성 오승인|양성 유보|공간 음성 승인|시간 음성 승인|유효 / 전체 승인|',
                '|:--|:--|--:|--:|--:|--:|--:|--:|']
        for key,nm in [('normal','기본'),('narrow','협폭')]:
            for method in 'GWZ':
                g=r[key][method]
                y,a,b=(g[x] for x in ('near','apart','replay'))
                count=y['approved']+a['approved']+b['approved']
                parts.append(f"|{nm}|{method}|{y['good']}/{y['n']}|{y['bad']}|{y['unconfirmed']}|"
                             f"{a['approved']}/{a['n']}|{b['approved']}/{b['n']}|{y['good']}/{count}|")
        q=r['rank']
        bounds=str(q['low']) if q['low']==q['high'] else f"{q['low']}~{q['high']}"
        parts+=['',f"정차 지지 상위 {q['requested']}건을 고르면 동점 처리에 따라 "
                f"{bounds}건이 유효했다. 다른 시각을 붙인 대조는 정차 입력이 같아 점수도 같다.",'',
                '|편|W 적중 / 양성|공간 오승인|시간 오승인|한 편 제외 적중 / 양성|',
                '|:--|--:|--:|--:|--:|']
        for sn in SPLIT[stage]:
            s=r['scenes'][str(sn)]['W']
            parts.append(f"|{sn:02}|{s['near']['good']}/4|{s['apart']['approved']}|"
                         f"{s['replay']['approved']}|{r['leave'][str(sn)]}/{4*(len(r['scenes'])-1)}|")
        parts+=['','[쌍별 정수 원장]('+stage+'-counts.json) · [독립 재계산]('+stage+'-audit.json) · '
                '[사후 근거 대조]('+stage+'-evidence.json) · [판정과 세부 집계]('+stage+'-results.json)','']
    parts+=['## 원장 읽기','',
            '편 → 구성(0·1 기본, 2 협폭) → 쌍(0·1 양성, 2 공간 음성, 3·4 시간 음성) 순이다. '
            'fit은 G 승인, accept는 W 승인, inliers는 정지 대응 개수, mass는 정지 강도 ×1,000이다. '
            'geo는 공간 오차 통과, mm은 반올림한 양방향 p95 큰 값(−1: 비교 불가), ref와 lag는 각각 '
            '주입·추정 시차(틱), hits는 최고 시차의 근접 시각 수, span은 그 범위, peak와 other는 최고점과 '
            '비인접 경쟁점 ×1,000, links는 해당 후보 관측 연결 쌍 수다. 차량 ID가 아니다.','',
            '사후 기록은 편-구성-쌍 순서다. ticks는 정합을 지지한 시각 수다. same은 같은 원본 차량, '
            'false는 서로 다른 차량, ghost는 모의 가짜 중심이 포함된 건수다. distinct와 largest는 이 검사에서 '
            '나온 서로 다른 원본 차량 쌍 개수와 그중 가장 많이 나온 한 쌍의 시각 수다. 개별 궤적을 싣지 않는다.']
    return '\n'.join(parts)+'\n'


if __name__=='__main__':
    (OUT/'tables.md').write_text(tables(),encoding='utf8',newline='\n')
