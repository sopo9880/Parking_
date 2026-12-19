"""Publish only aggregate metrics, documented evidence and independently generated synthetic media."""
from pathlib import Path
from collections import Counter
import csv,json
P=Path(__file__).resolve().parent;R=P.parent/'reports/integrated-observer'
def r(n):return json.loads((R/n).read_bytes())
def put(n,s):(R/n).write_text(s,encoding='utf8',newline='\n')
def main():
    a=r('aggregate.json');m=r('selection-matrix.json');z=a['site'];names=m['field_names'];rows=m['rows'];g=a['field_counts'];s=z['stream']
    jet=dict(status='미검증(연구 PC 기반 사전 점검)',hardware_tested='RTX 5060 Ti only',jetson_hardware_tested=False,pc=z['versions'],pc_timing_ms=z['timing'],pc_gpu_peak_allocated_B=z['peak_alloc_B'],pc_gpu_peak_reserved_B=z['peak_reserved_B'],pc_process_peak_working_set_B=z['peak_wset_B'],actual_mask_roi_bytes=s['roi_bytes'],dense_mask_equivalent_bytes=s['dense_equivalent_bytes'],requirements_not_results=dict(panel_hz=2,panels=3,bundle_p95_ms=500,shared_memory_goal_GiB=6,power='within chosen board power profile; unmeasured',duration_min=30))
    put('jetson.json',json.dumps(jet,ensure_ascii=False,indent=1)+'\n')
    with (R/'summary.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['window','panel','n','reported','MAE','exact','signed_hits','changes','erroneous_changes','stable'])
        for k,d in g.items():
            for n,v in [('all',d['pool'])]+[(str(i+1),t) for i,t in enumerate(d['views'])]:
                w.writerow([k,n,v['n'],v['reported'],v['mae'],v['exact'],v['signed_hit'],v['changes'],v['false_change'],v['stable']])
    lines=['# 10분야 자산 선별표','[전체 기계판독 표](selection-matrix.json). 기준 시점 Git 원격 233, 기존 로컬 236, 주간 181개 인덱스(181/181 원격 팁과 동일). 이름 합집합 242개: 양쪽 227, 로컬 전용 9, 원격 전용 6. 이번 브랜치는 제외. 242건은 고유 실험 수가 아니다.','',
    '각 행은 브랜치·커밋·주간 포함 여부·주 분야/관련 분야·문서 경로·해시·과거 매니페스트 대조 여부와 판정을 가진다. 분류는 브랜치명과 해당 커밋의 보고서 제목을 이용한 보수적 색인이고, 실제 사용 자산은 별도 수동 판정했다. 조건부는 실제 코드 기본값으로 켰다는 뜻이 아니다. 경로를 검증하지 못한 8건은 null로 남겼다. 161개 보고서의 원본 Git blob이 자체 매니페스트 값과 일치했고 나머지는 과거 매니페스트 검증으로 세지 않았다. reported_ratio_hint는 문서에서 자동 추출한 참고값으로 합격률이 아니다. 네 가지 실제 사용 항목과 나머지 보류의 이유를 구분했다.','',
    '|분야|주 색인 건수|이 버전에서의 선택·증거|남은 공백|','|---|---:|---|---|']
    summaries=[
    ('VM01 고정 Y 기준 검출·마스크만 채택. 이전 실행의 고정 Y 재현 669/669, 전체 분할 개선안은 채택하지 않음.','새 시설에서 실차별 마스크 정답'),
    ('기존 study-aisle-count의 match 함수 재사용. 전체 카운트 규칙은 과거 자동 역사 증감 0/14·0/6으로 미채택. 새 추적기는 공개 이상 입력과 합성으로 별도 검증.','현장 IDF1·오결합·장기 가림'),
    ('관측과 짧은 기억을 분리하되 수량에는 미반영. CM01 위치 39/45 그대로여서 기억으로 대수 가산하지 않음.','실제 가림/퇴장 구분'),
    ('DSR01 정지틱 합의 98.07%였으나 사건은 1,165 대 506. 행동은 관측 프록시만 표시.','정차/주차/입출차 정답'),
    ('AT01 통과 흔적의 주차영역 오표시 48→15, 기준선 적중도 함께 감소. 영상에서는 알려지지 않은 지면 눈금 대신 영상평면 후보로만 연결.','실제 주차면·통행로 경계'),
    ('OM01 16×12 화면 격자 표현만 참조. 판정 규칙은 3/5로 미채택. 공간 셀이 비어도 빈자리라 하지 않음.','보정된 2.5D/3D·다중 뷰 정합'),
    ('SC01 21,360 질의·사전 5/5. 원래 E 동시 표시시각 선택 함수만 채택. 독립 촬영 시각으로 승격 금지.','각 카메라 절대 시계·시야 연결'),
    ('AB01 오결합 위험. 실제 3화면 동일성 0/3 확인 상태 유지. 자동 중복 제거 미실행.','현장 간 동일 차량 쌍'),
    ('PVT01 오변경 84→91·실제 증감 15→14/31, TWW01 122→151·15→8/31. 둘 다 미채택.','시설 고유 수량·점유'),
    ('RBK01 사전 6/6, 2,292개 마스크 동등. 네 개씩 무손실 부분 읽기 채택. LMO01 294/294는 후보 중복판정이 필요할 때만 조건부.','실제 Jetson 전력/메모리·입력 지연')]
    for i,(choice,gap) in enumerate(summaries,1):lines.append(f"|{i}. {names[i-1]}|{sum(v['field']==i for v in rows)}|{choice}|{gap}|")
    lines+=['','## 직접 판단한 주요 자산','|자산·커밋|상태|증거/범위|','|---|---|---|']
    for v in rows:
        if v['status'] in ('inventory-only','protected'):continue
        name=v['branch'].split('/')[-1];dest=f"https://github.com/sopo9880/Parking_/blob/{v['source_tip']}/{v['report']}" if v['report'] and v['scope']!='local' else ''
        link=f'[{name}]({dest})' if dest else name
        lines.append(f"|{link} ({v['source_tip'][:8]})|{v['status']}|{v['reason']}|")
    lines+=['','inventory-only 224건은 기본 엔진이 호출하지 않는 조사 자산으로 묶었다. 이 분류는 그 연구 전체가 실패했다는 판정이 아니다. 미게시 LMI01은 보존만 했다.']
    put('selection-matrix.md','\n'.join(lines)+'\n')
if __name__=='__main__':main()

