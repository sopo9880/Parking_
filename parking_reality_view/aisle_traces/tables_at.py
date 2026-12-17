"""Generate paired operating points, paired omissions and error details from public totals."""
from config_at import SCENES, VIEWS, KINDS, TIMES, METHODS, OPTIONS, OUT, key, get
from judge_at import fold


def pct(v):
    return f'{100*v:.2f}' if v is not None else '미정'


def text():
    out=['# AT01 · 시간, 관측, 반례별 비교','',
         '[해석](README.md) · [개발](../../aisle_traces/FREEZE_ko.md) · [생성 코드](../../aisle_traces/tables_at.py)','',
         'K는 짧은 이동, T는 양쪽에 근거가 있는 통과, D는 반대 방향 사이 추가, J는 T를 옆으로 옮긴 대조다. '
         '모두 같은 반경을 썼다. 비율 단위는 %다. 기준선은 666개, 칸은 364개씩 **모든** 화면을 셌다. '
         '반복 기회 수이지 고유 장소 수가 아니다.','']
    for stage,label in (('test','주 평가 · 6월 7편'),('repeat','보조 재시험 · 8월 18편')):
        doc=get(stage+'-results')
        audit=get(stage+'-audit')['exposure']
        rows=get(stage+'-counts')
        ids=SCENES[stage]
        out+=['## '+label,'',f'[{stage} 정수]({stage}-counts.json) · [검산]({stage}-audit.json) · [판정]({stage}-results.json)','',
              '### 통행 흔적','',
              '기본 base, 전체 윤곽 clean, 윤곽 확대 bias. 주행 근접은 실제 중심 기록이 그 시간에 속력·거리 조건을 만족했는지 사후 분리한 값이다.','',
              '|윤곽|초|방법|기준선 적중 / 전체|적중률|칸 침범 / 전체|침범률|원래 중심 없는 칸 침범 / 기회|주행 근접 중 적중 / 기회|그 밖 적중|',
              '|:--|--:|:--|--:|--:|--:|--:|--:|--:|--:|']
        for kind in KINDS:
            for sec in TIMES:
                tag=key(kind,sec)
                z=doc['pooled'][tag]
                g=z['scope']
                d=audit[tag]
                for m in METHODS:
                    r=z['routes'][m]
                    out.append(f"|{kind}|{sec}|{m}|{r['road']}/{g['road']}|{pct(r['coverage'])}|{r['cell']}/{g['cell']}|{pct(r['intrusion'])}|"
                               f"{r['empty']}/{g['empty']}|{d[m+'_exposed']}/{d['exposed']}|{d[m+'_other']}|")
        sens=get(stage+'-continuity')['totals']
        out+=['','### 추적 연결에 대한 사후 민감도','',
              '6월은 기본, 8월은 전체 윤곽을 썼다. 실제로 잘못된 통과만을 골라낸 것이 아니다. '
              '임시 추적의 어느 부분에서든 실제 대응이 달라졌다면 그 추적에 속한 모든 통과 근거를 제거했다.','',
              f"통과 근거를 만든 추적 {sens['through_chains']:,}개 중 혼합 {sens['mixed_chains']:,}개. "
              f"근거점 {sens['support']:,}개 중 {sens['excluded']:,}개를 제외했다.",'',
              '|계산|기준선 적중|칸 침범|H 위치 적중|H 통로 근접|','|:--|--:|--:|--:|--:|',
              f"|원 판정|{sens['road']}|{sens['cell']}|{sens['hit']}|{sens['lane']}|",
              f"|혼합 제외|{sens['retained_road']}|{sens['retained_cell']}|{sens['retained_hit']}|{sens['retained_lane']}|"]
        transfer=get(stage+'-forward')
        f=transfer['counts']
        skipped=', '.join(map(str,transfer['skipped'])) or '없음'
        out+=['','### 다음 120초에 대한 보조 관찰','',
              '첫 120초에 표시한 위치에서 이후의 주행 근접을 조사했다. 240초 미만이라 제외한 편: '+skipped+'. '
              '다음 창에만 근접한 곳과 두 시기 모두 근접한 곳을 분리한다.','',
              '|방법|초기 표시|다음 창 적중 / 이후 근접|두 창 모두 적중 / 두 창 모두 근접|다음 창만 적중 / 다음 창만 근접|',
              '|:--|--:|--:|--:|--:|']
        for m in METHODS:
            out.append(f"|{m}|{f[m+'_marks']}|{f[m+'_matched']}/{f['future']}|{f[m+'_again']}/{f['again']}|{f[m+'_new']}/{f['new']}|")
        out+=['','### 위치 후보에 적용','',
              'R은 간격 추정, V는 다른 줄 대조, H는 V에서 T와 겹친 제안만 유보한다. 나머지는 R에서 해당 방법의 흔적과 겹친 제안을 뺀 것이다. '
              '‘통로 근접’은 칸 밖 제안 중 기준선까지 거리가 1.50m 이내인 경우다.','',
              '|윤곽|초|방법|제안|적중 / 목표|원래 중심 없음 적중|칸 밖|통로 근접|근접률|F1|',
              '|:--|--:|:--|--:|--:|--:|--:|--:|--:|--:|']
        for kind in KINDS:
            for sec in TIMES:
                z=doc['pooled'][key(kind,sec)]
                for m in OPTIONS:
                    q=z['positions'][m]
                    out.append(f"|{kind}|{sec}|{m}|{q['pred']}|{q['hit']}/{z['scope']['target']}|{q['natural']}|"
                               f"{q['outside']}|{q['lane']}|{pct(q['lane_rate'])}|{pct(q['f1'])}|")
        out+=['','### 기본 120초 · 시점 대조와 한 편 제외','',
              '왼쪽은 기본 120초, 오른쪽은 clean 120초다. 세 시점은 같은 장면이며 각 편을 뺄 때 시점들도 함께 제외한다.','',
              '|시점 또는 편|K 적중률|T 적중률|J 적중률|K 칸 침범|T 칸 침범|제외 시 T−J (%p)|통로 근접 V→H|적중 V→H|제외 시 줄어든 근접 수|',
              '|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|']
        for i in list('NBC')+list(ids):
            one=type(i)==int
            sel=[i] if one else ids
            views=VIEWS[stage] if one else i
            z=fold(rows,sel,views)['routes']
            p=fold(rows,sel,views,'clean')['positions']
            a=doc['leave'].get(str(i))
            delta=pct(a['road_delta']) if a else '해당 없음'
            decrease=str(a['lane_reduction']) if a else '해당 없음'
            out.append(f"|{i}|{pct(z['K']['coverage'])}|{pct(z['T']['coverage'])}|{pct(z['J']['coverage'])}|"
                       f"{z['K']['cell']}|{z['T']['cell']}|{delta}|{p['V']['lane']}→{p['H']['lane']}|"
                       f"{p['V']['hit']}→{p['H']['hit']}|{decrease}|")
        out+=['']
    return '\n'.join(out)


if __name__=='__main__':
    (OUT/'tables.md').write_bytes(text().encode())
