# AT01 · 익명 이동 궤적에서 통과한 공간 찾기

[연구 결과](../reports/aisle-traces/README.md) · [영상](../reports/aisle-traces/AT01.mp4) · [공개 검산](../reports/aisle-traces/validation.md) · [사전 계획](PROTOCOL_ko.md) · [확정 방식](FREEZE_ko.md)

통행 근거가 있는 **구간**만 찾는다. 도로 끝이나 정차 지점을 자동으로 주차면으로 해석하지 않는다. 입력은 한 화면의 초기 지면 윤곽과 시각별 차량 중심, 출력은 추정 국소 평면에서 근거점을 중심으로 하는 원판들의 합집합이다. 현장 사진이나 민감한 기록은 필요 없다.

## 1. 게시물만 검사

저장소를 체크아웃한 뒤 루트에서 아래 명령을 실행한다. 첫 단계에는 원자료와 외부 패키지가 필요 없다. [검증기](check_bundle.py)는 코드와 상위 자료 지문, 모든 공개 정수의 분해·합산·시점별 및 한 편 제외 비교·사전 판정·RC01 일치, HTML과 표 재생성, 파일 지문을 검사한다. --write는 제작용이므로 재검증에 쓰지 않는다.

~~~powershell
Set-Location parking_reality_view/aisle_traces
python -B -S check_bundle.py
python -B -m unittest discover -q
python -B render_at.py decode
~~~

[합성 시험](test_at.py)은 NumPy, SciPy, PyYAML을 사용한다. [영상](../reports/aisle-traces/AT01.mp4) 전체 복호화는 FFmpeg와 ffprobe가 필요하다. [SHA-256 목록](../reports/aisle-traces/sha256sums.txt)의 기준은 parking_reality_view이고 목록 자체는 제외한다.

## 2. 가상의 입력으로 실행

~~~python
import numpy as np
from aisles import trace, links, cover
t=np.arange(81,dtype=np.int32)       # 한 칸이 0.2초
p=np.stack([t*.4,t*0],axis=1)         # 설명용: 처음부터 국소 평면이라고 둔다
h=trace(np.eye(3),t,p,links(t,p),30)
print(cover(h["T"],p[[0,40,80]]))      # [False True False]
from demo_at import toy
print(toy())                           # 정차 종료점: K True, T False
~~~

실제 인터페이스는 [aisles.py](aisles.py)의 links, trace, cover다. 같은 시각의 중복 시각값은 허용하되 시각순으로 정렬한 화면 좌표 (N,2)와 정수 틱 (N,)을 준다. 시각당 한 추적에는 한 점만 남는다. 위 예시의 단위행렬 대신 [LM01](../local_metric/metric.py)의 fit(marks,"P")를 사용한다. marks는 각 차마다 차량의 **긴 변부터** 순서대로 적은 지면 네 꼭짓점, 즉 (N,4,2)다. 첫 두 점의 방향은 앞뒤 구분과 무관하다. 보정에 실패하면 통행 근거는 비어 있다. 좌표축은 카메라마다 다르므로 다른 카메라의 점을 함께 넣지 않는다.

## 3. 공개 수치 자료부터 재현

사용 환경: Python 3.12.10, NumPy 2.4.6, SciPy 1.17.1, PyYAML 6.0.3. 내려받을 때는 requests가 필요하다. 수 GB의 저장 공간과 저장소를 벗어난 새 폴더를 사용한다. 실제로는 이전 캐시에서 선행 자료를 재사용했다. 아래 명령에서 첫 두 폴더를 갖고 있다면 MS_CACHE와 LM_CACHE를 각각의 annotations 폴더로 지정하고 해당 다운로드를 생략한다.

~~~powershell
# 위와 같은 aisle_traces 폴더
$root = Join-Path $env:LOCALAPPDATA ('AT01-' + [guid]::NewGuid())
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:MS_STORE = Join-Path $root 'ms'
python -B ../motion_sign/sources.py --scenes 1 2 10 11 12 13 14 16 18 20 22 23 26 27 29 30
$env:MS_CACHE = Join-Path $env:MS_STORE 'annotations'
$env:DLP_EXISTING = $env:MS_CACHE
$env:MS_STORE = Join-Path $root 'lm'
python -B ../local_metric/data_lm.py
$env:LM_CACHE = Join-Path $env:MS_STORE 'annotations'
$env:MS_STORE = Join-Path $root 'at'
python -B fetch_at.py data
python -B fetch_at.py map
~~~

[배포 기록](https://zenodo.org/records/10084683)과 [지도 고정본](https://github.com/MPC-Berkeley/dlp-dataset/blob/7c58963d897b072abcfe46b39eb8d6ed9f3f3ade/dlp/parking_map.yml)을 사용한다. 03~09편은 [추가 명세](../reports/aisle-traces/inputs.json)의 수치 파일 35개다. 두 선행 명세는 22편 110개다. 코드가 DOI, 크기, MD5, SHA-256을 확인한다. 받은 개별 주석을 저장소에 복사하지 않는다. 네트워크 연결이 필요했던 단계는 자료와 지도 받기뿐이다. 아래 명령은 오프라인에서 실행한다.

~~~powershell
python -B predict_at.py dev test repeat
if ($LASTEXITCODE) { throw 'predict' }
python -B measure_at.py dev test repeat
if ($LASTEXITCODE) { throw 'measure' }
python -B audit_at.py dev test repeat
if ($LASTEXITCODE) { throw 'audit' }
python -B holdout_at.py dev test repeat
if ($LASTEXITCODE) { throw 'forward' }
python -B continuity_at.py test repeat
if ($LASTEXITCODE) { throw 'continuity' }
python -B -S -c "from config_at import *;need(all(read(store()/(s+'-continuity.json'))==get(s+'-continuity') for s in ('test','repeat')),'continuity')"
python -B -S -c "from config_at import *;need(all(read(store()/(s+'-'+k+'.json'))==get(s+'-'+k) for s in SCENES for k in ('seal','counts','results','audit','forward')),'reproduction')"
~~~

개발, 주 검증, 보조 재시험의 결과를 섞지 않는다. 첫 명령은 참조 지도를 읽지 않는다. 두 번째 명령은 공개 지문과 다르면 검증 채점을 거절한다. 환경에 따라 최적화 결과의 마지막 비트가 달라질 수 있으며 이때 지문을 대체하지 않는다. 대체 공간에 기록한 최초 개발 실험과 확정 개발 자료의 예측·집계·검산이 일치했다. 재현할 때는 확정본을 실행한다. [두 번째 120초 대조](TRANSFER_ko.md)는 주 판정과 분리한 분석이다. [혼합 추적 제외](continuity_at.py)는 가능한 연결 오류의 영향을 확인하는 사후 진단으로, 추론이 아니라 검산할 때만 주석의 식별 열을 본다.

## 4. 시연 재생 및 검사

[오프라인 시연](../reports/aisle-traces/index.html)을 내려받아 연다. 6개 장면을 클릭하거나 좌우 화살표로 이동한다. 첫 장면의 슬라이더는 가상의 경로를 재생한다. 색점은 15초 전체를 기준으로 계산했다. 실제 주행 경로나 차량 좌표를 넣지 않았다.

~~~powershell
# 저장소 밖 MS_STORE, Playwright, Microsoft Edge, FFmpeg와 ffprobe 필요
python -B render_at.py check
~~~

별도 복제본에서 시연을 제작하려면 순서대로 python -B demo_at.py, python -B -S tables_at.py, python -B render_at.py render를 실행한다. 렌더링 환경과 영상 코덱에 따라 파일 바이트가 달라질 수 있어 검증과 분리한다.
