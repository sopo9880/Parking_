# TR01 · 두 구간에서 시차가 유지되는지 검사하기

[연구 보고서](../reports/time-replication/README.md) · [시연](../reports/time-replication/TR01.mp4) · [검산 기록](../reports/time-replication/validation.md) · [사전 계획](PROTOCOL_ko.md) · [확정 방식](FREEZE_ko.md)

앞 구간에서 제안한 상대 시차를 뒤의 움직임으로 반증하는 실험이다. 카메라의 시야나 시계를 수동으로 맞추지 않는다. 입력은 모의 관측이고 출력은 연구용 승인 또는 유보다. 차량을 하나로 합치거나 고유 수량을 계산하지 않는다.

## 공개본 확인

저장소 루트에서 실행한다. 표준 라이브러리만으로 파일·수치·판정·원장·문서 지문과 DW01 회귀 일치 여부를 확인할 수 있다. 두 번째 단계는 NumPy·SciPy·PyYAML, 세 번째는 FFmpeg·ffprobe를 쓴다. 공개본 확인에는 외부 자료가 필요 없다.

~~~powershell
Set-Location parking_reality_view/time_replication
python -B -S check_bundle.py
python -B -m unittest discover -q
python -B render_tr.py decode
~~~

## 가상 입력

~~~python
from demo_tr import scene
from phase import compare, decisions
for mode in ("steady", "jump", "silent", "sparse", "echo"):
    first, pooled, second, challenge = compare(*scene(mode))
    print(mode, first.lag, second.lag, decisions(first, pooled, second, challenge))
~~~

[합성 예제](demo_tr.py)의 결과는 순서대로 W(첫 승인), P(두 구간 합산), H(두 번 독립 승인), R(후속 반증)이다. 1틱은 0.2초이며 B의 표시 시각에서 A의 것을 뺀 값이 시차다. 두 번째 승인 시차가 0이라고 해서 정시라는 뜻은 아니다. 이동 증거가 비어도 기본값으로 0을 돌려주므로 승인과 항상 함께 본다.

[판정기](phase.py)는 DW01의 정차 정합 후보와 첫 두 이동열, 후속 두 이동열을 받는다. 각각 N행의 틱·국소 x·y·변위 두 성분·화면별 연결 번호다. 화면 간 연결 번호를 비교하지 않는다. 첫 구간은 400틱, 후속 구간은 388틱이다. 지면 윤곽과 익명 중심에서 시작한다면 [추정 절차](predict_tr.py)와 [DW01 인터페이스](../dual_witness/README.md)를 참고한다. 화면별 국소 평면에서만 움직임을 구하고, 공통 좌표의 정답을 판정기에 넣지 않는다.

## 입력부터 재현

자료는 공개 [DLP 주차장 수치 주석](https://zenodo.org/records/10084683)이다. Python 3.12.10, NumPy 2.4.6, SciPy 1.17.1과 PyYAML을 사용했다. 원자료가 없으면 [AT01 자료 준비 방법](../aisle_traces/README.md)에서 fetch_at.py data까지만 실행한다. 지도는 필요 없다. 이전 연구 캐시가 있으면 MS_CACHE, LM_CACHE, AT_CACHE를 각각의 annotations 폴더로 지정한다. 저장 위치는 별도의 빈 폴더를 쓴다.

~~~powershell
# time_replication에서 실행. AT01 자료 준비 직후라면 AT_CACHE도 지정한다.
if (-not $env:AT_CACHE) { $env:AT_CACHE = Join-Path $env:MS_STORE 'annotations' }
$env:MS_STORE = Join-Path $env:LOCALAPPDATA ('TR01-' + [guid]::NewGuid())
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B predict_tr.py dev june test
if ($LASTEXITCODE) { throw 'predict' }
python -B score_tr.py dev june test
if ($LASTEXITCODE) { throw 'score' }
python -B audit_tr.py dev june test
if ($LASTEXITCODE) { throw 'audit' }
python -B post_tr.py dev june test
if ($LASTEXITCODE) { throw 'support' }
python -B -S -c "from config_tr import *;need(all(read(store()/(s+'-'+k+'.json'))==get(s+'-'+k) for s in SPLIT for k in ('seal','counts','results','audit','evidence')),'reproduction')"
~~~

자료 준비 후에는 오프라인으로 실행한다. [채점](score_tr.py)은 미리 등록한 출력 지문이 다르면 중단한다. 수치 라이브러리·실행 환경 차이가 있으면 지문을 임의로 교체하지 않는다. [검산](audit_tr.py)은 정합기의 공간 색인·위상 투표 코드를 호출하지 않는다. [사후 진단](post_tr.py)은 채점과 분리한 뒤에만 같은 원본 차량이 두 창에서 반복되었는지 확인한다.

## 오프라인 전시물

[HTML](../reports/time-replication/index.html)을 다운로드해 연다. 상단 주제와 탭을 눌러 조건을 바꾸고, 처음 세 상태는 슬라이더 또는 재생 버튼으로 두 시간대를 비교한다. 좌우 화살표로 17개 상태를 넘길 수 있다. Playwright와 Microsoft Edge가 있으면 저장소 밖 MS_STORE를 지정하고 python -B render_tr.py check로 영상과 표시 상태를 확인한다. 별도 복제본에서 제작하려면 demo_tr.py, tables_tr.py, render_tr.py render 순으로 실행한다. --write는 제작할 때만 쓰고 원본 검산에는 쓰지 않는다.
