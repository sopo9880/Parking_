"""Tables generated from the public integer records; no raw locations needed."""
from settings import get, REPORT, AM, PM, TEST, VIEWS, KINDS, METHODS
from decision_rc import study


def pct(x):
    return f'{100*x:.2f}' if x is not None else '미정'


def text():
    d=get('test-results')
    raw=get('test-counts')
    rows=['# RC01 · 정수 집계와 민감도','',
          '[요약](README.md) · [원 정수표](test-counts.json) · [산출 코드](../../row_completion/tables_rc.py)','',
          '기본 base와 20% 크기 편향 bias가 주 조건이다. clean은 전체 윤곽, sparse는 12%, half는 화면 절반, severe는 교란 강화, few는 5개만 남겼다. 조건별 목표 분모가 다르다. 비율 단위는 %다.','']
    for k in KINDS:
        a=d['pooled'][k]
        s=a['scope']
        rows+=['## '+k,'',
               f"관측 {s['input']:,}개, 관측 중심이 속한 칸 {s['seen']:,}개, 나머지 목표 {s['missing']:,}개. 목표 중 원래 중심이 없는 칸 {s['natural']:,}개. 직접 관측만 쓴 전체 F1 {pct(a['direct_f1'])}%.",'',
               '|방법|제안|적중|원래 중심 없음 적중|정밀도|재현율|F1|엄격 F1|칸 밖|그중 통로 근접|근접 비율|전체 F1|',
               '|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|']
        for m in METHODS:
            g=a['methods'][m]
            rows.append('|'+m+'|'+'|'.join(str(g[x]) if isinstance(g[x],int) else pct(g[x]) for x in
                ('pred','hit','natural','precision','recall','f1','strict_f1','outside','lane','lane_fraction','whole_f1'))+'|')
        rows+=['']
    rows+=['## 같은 장면에서의 F1 차이','',
           '단위 %p. 구간은 오전 3묶음과 오후 3묶음을 각각 재표집한 729개 차이의 2.5·97.5백분위다. 마지막 열은 시간순으로 세 편씩 한 묶음을 제외했을 때의 차이다.','',
           '|조건|R에서 뺀 방법|차이|구간|각 묶음 제외|','|:--|:--|--:|:--|:--|']
    for k in ('base','bias'):
        for m in ('F','F265','F285','M'):
            row=d['paired'][k][m]
            rows.append('|'+k+'|'+m+'|'+pct(row['delta'])+'|'+' ~ '.join(map(pct,row['interval']))+'|'+', '.join(map(pct,row['leave']))+'|')
    rows+=['','## 시점·시간별 F1과 통로 근접 수','',
           '|조건|구분|F|R|V|통로 R|통로 V|','|:--|:--|--:|--:|--:|--:|--:|']
    for k in ('base','bias','clean'):
        for label,ids,views in [(j,TEST,j) for j in VIEWS['test']]+[('오전',AM,'NBC'),('오후',PM,'NBC')]:
            z=study(raw,'test',k,ids,views)['methods']
            rows.append('|'+k+'|'+label+'|'+'|'.join(pct(z[m]['f1']) for m in 'FRV')+f"|{z['R']['lane']}|{z['V']['lane']}|")
    rows+=['','## 편별 실패','',
           '세 시점을 합친 기본 조건. 맞힌 칸과 통로 근접 오류가 동시에 줄었는지 분리해 본다.','',
           '|편|목표|R 적중|V 적중|R 통로 근접|V 통로 근접|R 적중 중 원래 중심 없음|','|:--|--:|--:|--:|--:|--:|--:|']
    for i in TEST:
        d=study(raw,'test','base',[i],'NBC')
        r,v=d['methods']['R'],d['methods']['V']
        rows.append(f"|{i}|{d['scope']['missing']}|{r['hit']}|{v['hit']}|{r['lane']}|{v['lane']}|{r['natural']}|")
    return '\n'.join(rows)+'\n'


if __name__=='__main__':
    (REPORT/'tables.md').write_bytes(text().encode())
