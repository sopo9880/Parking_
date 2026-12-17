# DW01 · 서로 겹치는 시야와 시차를 함께 추정하기

[결과와 한계](../reports/dual-witness/README.md) · [사전 계획](PROTOCOL_ko.md) · [구현 고정 기록](FREEZE_ko.md) · [검산](../reports/dual-witness/validation.md) · [시연](../reports/dual-witness/DW01.mp4)

**연구용 후보**다. 두 화면의 정차 분포와 다른 시간대의 이동으로 시공간을 정합한다. 한 장소의 수치 주석을 세 카메라로 투영한 시험에서 시간 오승인 두 건이 남았다. 이 결과를 차량 중복 차감이나 자동 추적 인계에 쓰지 않는다.

## 게시본 검사

저장소 루트에서 시작한다. 첫 명령은 Python 표준 라이브러리만 사용하며 공개 원장, 대조 조건, 사후 근거 분해, 표와 HTML 재생성, 상위 자료·코드·공개 파일 지문을 확인한다. --write는 제작용이다.

~~~powershell
Set-Location parking_reality_view/dual_witness
python -B -S check_bundle.py
python -B -m unittest discover -q
python -B render_dw.py decode
~~~

실험은 Python 3.12.10, NumPy 2.4.6, SciPy 1.17.1 및 PyYAML 환경을 썼다. 영상 복호화에는 FFmpeg와 ffprobe가 필요하다.

## 자료 없이 정합기 실행

~~~python
from demo_dw import example
print(example())
# anchors 36, lag 5, hits 40, wrong 0, confirmed True, replay False
~~~

[직접 만든 네 줄의 정차 분포](demo_dw.py)를 뒤집고 순서를 섞은 뒤, 같은 경로의 시계를 한쪽만 1초 늦춘다. 다음은 [정합기](witness.py)의 호출 예다.

~~~python
from witness import anchor, propose, movers, clock, raster

def align(marks_a, marks_b, early_a, early_b, flow_a, flow_b):
    a, b = anchor(marks_a, *early_a), anchor(marks_b, *early_b)
    c = propose(a, b)
    if c is None:
        return None
    check = clock(c, movers(a, *flow_a), movers(b, *flow_b))
    if not check.ok:
        return None
    return raster(a, b, c), check.lag
~~~

marks는 차량의 긴 변부터 차례대로 기입한 최초 지면 윤곽 (N,4,2)이다. 각 시간 창은 정수 5Hz 틱 (N,)과 같은 순서의 화면 중심 (N,2)이다. 틱과 좌표순으로 정렬하고 창마다 틱을 0부터 센다. early는 30초, flow는 80초를 썼다. 카메라 사이나 창 사이에 식별자를 넘기지 않는다. 반환값이 있으면 A 화면에서 B 화면으로 보내는 3×3 행렬과 B 틱에서 A 틱을 뺀 시차다. None은 비중첩 확정이 아니라 유보다. 같은 차량이라는 뜻도 아니다.

## 수치 주석에서 전체 재현

[DLP 공개 자료](https://zenodo.org/records/10084683)의 수치 주석만 필요하다. [AT01의 자료 준비](../aisle_traces/README.md)에서 **첫 다운로드 블록의 fetch_at.py data까지만** 수행한다. 지도 수집·이전 실험은 필요 없다. 기존 캐시가 있으면 MS_CACHE, LM_CACHE, AT_CACHE를 각각 MS01, LM01, AT01의 annotations 폴더로 지정하고 내려받기를 건너뛴다. 예측물을 둘 MS_STORE는 반드시 저장소 밖의 빈 폴더다.

~~~powershell
# dual_witness 폴더에서 실행. AT01 자료 준비를 막 마쳤을 때만 다음 한 줄을 사용한다.
$env:AT_CACHE = Join-Path $env:MS_STORE 'annotations'
$env:MS_STORE = Join-Path $env:LOCALAPPDATA ('DW01-' + [guid]::NewGuid())
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
python -B predict_dw.py dev test later
if ($LASTEXITCODE) { throw 'predict' }
python -B score_dw.py dev test later
if ($LASTEXITCODE) { throw 'score' }
python -B audit_dw.py dev test later
if ($LASTEXITCODE) { throw 'audit' }
python -B post_dw.py dev test later
if ($LASTEXITCODE) { throw 'support' }
python -B -S -c "from config_dw import *;need(all(read(store()/(s+'-'+k+'.json'))==get(s+'-'+k) for s in SPLIT for k in ('seal','counts','results','audit','evidence')),'reproduction')"
~~~

실행마다 등록 지문과 다른 결과를 덮어쓰지 않는다. 특히 [예측](predict_dw.py)은 참조 순서·정답을 추론기에 보내지 않으며 [채점](score_dw.py)이 공개된 예측 지문을 확인한다. 수치 라이브러리 차이로 지문이 다르면 기존 공개 지문을 교체하지 말고 별도 결과로 기록한다. [독립 검산](audit_dw.py)과 [사후 원본 대조](post_dw.py)는 목적이 다르다. 후자만 이동 근거와 원본 차량의 대응을 풀어 본다.

## 그림과 영상

[오프라인 HTML](../reports/dual-witness/index.html)을 내려받아 브라우저에서 연다. 상단 장면과 오른쪽 탭, 좌우 화살표를 사용한다. 첫 장면에서 재생·슬라이더로 합성 예를 비교한다. Playwright, Microsoft Edge와 FFmpeg가 있으면 별도 저장 폴더를 지정한 상태로 python -B render_dw.py check를 실행해 102개 화면 상태와 MP4를 검사할 수 있다. 별도 작업 복제본에서 직접 제작하려면 demo_dw.py, tables_dw.py, render_dw.py render 순서로 진행한다. 렌더링 바이트는 운영체제·코덱에 따라 달라질 수 있다.
