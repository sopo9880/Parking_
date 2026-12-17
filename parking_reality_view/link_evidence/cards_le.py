"""Build the standalone exhibit from aggregate values only."""
import json
from tables_le import (BASE, REPORT, get, pct, SITES, DIRECTIONS, SOURCE, values, rate, interval)


def page(title, tag, heading, label, message, note, rows=(), badge='', kind='bars'):
    return dict(title=title, tag=tag, heading=heading, label=label, message=message,
                note=note, rows=rows, badge=badge, kind=kind)


def bar(caption, number, total, tone=0):
    return [caption, f'{number:,}', 100*number/max(total, 1), tone]


def score(caption, value, tone=0):
    return [caption, pct(value), (value or 0.)*100, tone]


def make():
    diag = get('diagnosis')['total']
    source = get('counts')
    main = source['total']
    perf = get('results')
    h = get('witness')['rows']
    transfer = get('transfer')
    x = main['X']
    slides = []

    def add(topic, options):
        slides.append(dict(name=topic, options=options))

    opening = []
    for tag, status, desc, note in [
            ('검출 누락','같은 차가 남아 있다','오른쪽 점선은 직전 위치다. 현재 검출이 빠져도 같은 차를 뒷받침할 단서가 있는지 두 사진을 비교한다.',
             '상자가 빠져도 차가 떠났다고 볼 수 없다.'),
            ('빈자리','그 자리에 차가 없다','왼쪽과 같은 위치를 그대로 복사하면 빈 곳에 차가 남는다. 이 때문에 유지 판단에도 반대편 사진이 필요하다.',
             '빈 위치를 보더라도 시설 밖으로 나간 경로는 모른다.'),
            ('교체','다른 차가 같은 자리에 있다','앞뒤 수는 모두 세 대다. 두 장의 위치가 겹쳐도 차량이 같다는 보장은 없다. 이번 실험은 검출이 한쪽만 남은 경우를 다룬다.',
             '이미 연결된 교체 여부는 이번 복구의 범위 밖이다.')]:
        opening.append(page('상자가 사라지면, 차도 사라졌을까?',tag,
           '같은 카메라의 두 시점', '합성 예시', desc, note, badge=status, kind='cars'))
    add('질문',opening)

    d = diag['all']
    lost = d['same'] - d['hit']
    one = d['old_only'] + d['now_only']
    add('진단',[
        page('연결보다 먼저 놓친 위치를 찾았다','연결 실패',f"놓친 연결 {lost:,}건의 구성",
             '한쪽 이상 위치 실패',f"{d['same']-d['both']:,}건은 두 사진 중 적어도 한 곳에서 위치를 맞히지 못했다. 양쪽을 맞히고도 잇지 못한 경우는 {d['both']-d['hit']:,}건이다.",
             '설계용 실제 사진 5,750쌍 중 중복 ID 등 46쌍은 제외했다.',
             [bar('양쪽 모두 놓침',d['neither'],lost,1),bar('한쪽만 놓침',one,lost,2),bar('양쪽 적중, 연결 실패',d['both']-d['hit'],lost,3)],
             rate(d['same']-d['both'],lost)),
        page('두 위치가 정확할 때만 보면 거의 완벽하다','분모 비교','기존 연결 적중률',
             '서로 다른 분모',f"분자는 모두 {d['hit']:,}건이다. 검출 단계에서 사라진 질문을 빼면 연결 성능이 더 높아 보인다.",
             '정답의 차량 ID는 실험 채점에만 사용했다.',
             [score('양쪽 위치 적중 중',d['hit']/d['both'],1),score('모든 동일 ID 중',d['hit']/d['same'],2),
              score('소형 동일 ID 중',diag['small']['hit']/diag['small']['same'],3)], f"{d['same']:,}건"),
        page('한쪽의 차량 위치를 질문으로 쓴다','복구 기회','어디까지 시도할 수 있었나',
             '반대편을 읽을 기회','한쪽 사진에만 위치가 맞은 경우라도 이미 다른 상자에 연결됐으면 제외한다. 남은 위치를 기준으로 양쪽 사진을 비교한다.',
             '직접 투영 적합은 정답을 아는 분석이다. 실제 복구 수가 아니다.',
             [bar('한쪽 위치만 적중',one,one),bar('그중 짝이 없는 위치',d['old_free']+d['now_free'],one,1),
              bar('단순 투영도 위치 적합',d['old_covered']+d['now_covered'],one,2)],f"{d['old_free']+d['now_free']:,}건")])

    choices = []
    for g in SITES:
        t = main[g]
        opts = [('K','K  모두 유지'),('N','N  밝기 상관'),('S','S  한 장 확인'),('P','P  두 장 비교')]
        val = values(t,'P')
        choices.append(page('두 사진을 읽으면 같은 차를 더 찾을까?',g+'  '+SITES[g],
          f"복구 F1  /  {t['pairs']:,}쌍 · 기회 {t['gt']:,}건",'P의 복구 정밀도',
          f"유지 제안 {val['pred']:,}건 중 {val['hit']:,}건이 맞았다. 한쪽만 맞은 기회 전체를 기준으로 한 재현율은 {pct(val['recall'])}다.",
          '주 평가 X는 70% 정밀도 기준 미달이다. U·C1은 별도 보조 자료다. C1은 X와 날짜가 겹친다.',
          [score(label,values(t,m)['f1'],int(m=='P')) for m,label in opts],pct(val['precision'])))
    add('복구',choices)

    events = []
    for cohort in ('X','U'):
        t = main[cohort]
        for op,title in DIRECTIONS.items():
            q = perf['results'][cohort]['change'][op]
            b, p = (values(t,m,op) for m in ('B','P'))
            cost = (f"정답 {p['gt']:,}건 중 맞혔던 {q['lost']:,}건을 잃어 재현율이 {100*q['recall_loss']:.2f}%p 낮아졌다."
                    if q['lost'] else f"정답 {p['gt']:,}건 중 맞힌 수는 {p['hit']:,}건으로 같다.")
            events.append(page('경보를 늦추는 대가도 따로 측정했다',cohort+'  '+title,
                 f"{SITES[cohort]}  /  {title} 후보 중 오경보", '오경보 감소율',
                 f"변화 F1은 {pct(b['f1'])}에서 {pct(p['f1'])}로 올랐다. {cost}",
                 'P가 지지한 위치를 보류한 가정이다. 실제 경보나 기록을 삭제하지 않았다.',
                 [bar('B  기본 검출',b['fp'],b['fp'],2),bar('P  두 장 비교 후',p['fp'],b['fp'],1)],
                 pct(q['reduction'])))
    add('경보',events)

    errors = []
    for g,t in main.items():
        bad = t['P_pred'] - t['P_hit']
        errors.append(page('반대쪽을 보기 전에 출발 상자가 틀릴 수 있다',g+'  '+SITES[g],
            f"복구 비적중 {bad:,}건의 구성",'출발점 미적중',
            '처음 차로 잡은 상자는 실제 차체와 정답 영역이 충분히 겹치지 않을 수 있다. 다른 검출기의 도움을 받을 수 있을까?',
            '정답에 대응하지 않았다는 뜻이다. 차가 없었다고 단정할 수는 없다.',
            [bar('출발점 미적중',t['P_bad_anchor'],bad,2),bar('반대쪽 ID 없음',t['P_changed'],bad,3),
             bar('그 밖의 위치 오류',bad-t['P_bad_anchor']-t['P_changed'],bad)],
             f"{t['P_bad_anchor']:,}건"))
    add('원인',sorted(errors,key=lambda a:['X','U','C1'].index(a['tag'].split()[0])))

    memory = []
    for s, title in [('K','K  무조건 유지'),('P','P  두 번 확인')]:
        r = values(x,s,'history')
        memory.append(page('두 시점 모두 놓쳤다면 한 장 더 거슬러 본다',title,
          f"세 장 묶음 {x['history_pairs']:,}개  /  기회 {x['history_gt']}건",'두 시점 모두 적중',
          f"더 오래된 한 장의 차를 나중 두 사진에서 각각 확인한다. {r['pred']:,}건 제안 중 {r['hit']}건이 맞았다. 정밀도 {pct(r['precision'])}다.",
          '과거 단서가 없는 차량은 이 방법으로 복원할 수 없다.',
          [bar('위치까지 복구',r['hit'],r['pred'],1),bar('나중 ID 없음',x[s+'_history_stale'],r['pred'],2),
           bar('나머지 미적중',r['fp']-x[s+'_history_stale'],r['pred'])],
          f"{r['hit']} / {r['gt']}"))
    add('기억',memory)

    checks = []
    for key, text in [('precision','정밀도'),('recall','재현율'),('f1','F1')]:
        checks.append(page('다른 검출기도 지지해야 더 안전할까?',text,
          '주 평가 X를 다시 사용한 탐색  /  '+text,'출발 지지까지 요구하면',
          'I와 다른 검출기 H가 처음 상자를 지지할 때만 P를 채택하면 정밀도는 높아진다. 대신 P가 이미 맞힌 209건을 잃는다.',
          '같은 자료로 정한 조건이다. 원래 복구 판정은 미달로 유지한다.',
          [score(title, values(h['X'],m)[key],color) for m,title,color in
           [('P','P  두 장 비교',1),('A','A  출발 지지 + P',2),('H','H  상대 지지만',0),('J','J  양쪽 지지 + P',3)]],
          '731 → 522건'))
    add('교차 확인',checks)

    outcomes = []
    for name, title in SOURCE.items():
        v = transfer['total'][name]
        outcomes.append(page('두 증거를 합친 결과는 장소마다 달랐다', title, title+'  /  복구 F1',
           'L의 정밀도',
           'L은 반대편을 H가 지지하거나, 출발점을 H가 지지하고 P도 동의할 때 유지한다. '+
           ('P 대비 차이의 날짜 구간은 '+interval(transfer['ci'][name]['P'])+'%p다.' if name in ('cnr','ufpr05') else
            'H가 놓친 곳이 많아 지지를 요구하면 복구 수가 크게 줄었다.'),
           '최초 진단용 날짜의 추가 대조다. 결합식은 자료 간 전이 기준을 통과하지 못했다.',
           [score(tag, values(v,m)['f1'],tone) for m,tag,tone in
            [('P','P  두 장 비교',0),('H','H  상대 지지',0),('W','W  P 또는 H',3),('L','L  조건부 결합',1)]],
           pct(values(v,'L')['precision'])))
    add('전이',outcomes)
    add('결론',[
        page('다시 살필 후보로 쓰되, 기록은 지우지 않는다','판정','지금 알 수 있는 것',
             '사용 범위','한쪽 검출이 사라졌을 때 원본 두 장을 다시 보는 절차를 보존한다. 주차장 운영 앱과 실제 상태는 변경하지 않았다.',
             '기술별 판정이다. 새 현장과 Jetson 성능은 확인하지 않았다.',
             [['복구 정밀도','미달','64.35%  /  기준 70%',2],['변화 오경보','충족','등장·소실 모두 감소',1],
              ['조건부 결합','미달','카메라별 전이 불안정',2]],'검토용','verdict'),
        page('다음에는 차가 사라진 순간을 확인해야 한다','다음 질문','검증에 필요한 세 가지 기록',
             '확인하지 않은 것','카메라 간 차량 신원이나 전체 고유 대수를 구하지 않았다. 두 사진의 차이를 입출차 사건으로 바꾸지 않는다.',
             '화면은 합성 도식과 비식별 집계다. 원본·개별 좌표·ID·가중치는 포함하지 않았다.',
             [['관측','검출','현재 화면의 차체 위치',1],['추정','지지','같은 위치의 차량 단서',3],
              ['미확인','보류','가림·이동 경로와 신원',2]],'연속 관측','verdict')])
    return slides


def build():
    payload = json.dumps(make(), ensure_ascii=False, allow_nan=False, separators=(',',':'))
    assert '<' not in payload and '://' not in payload
    return (BASE/'exhibit.template').read_text(encoding='utf8').replace('@@DATA@@',payload).encode('utf8')
