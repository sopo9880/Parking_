# RC01 · 주차 구조 후보를 만드는 줄 간격 추정기

[결과](../reports/row-completion/README.md) · [시연](../reports/row-completion/RC01.mp4) · [사전 근거](PROTOCOL_ko.md) · [확정 수치](FREEZE_ko.md) · [검산 범위](../reports/row-completion/validation.md)

같은 시각의 차량 지면 사각형들을 넣으면, [판독기](rows.py)는 차량의 중심 O와 사이에 있을 법한 위치를 분리해 반환한다. 출력 좌표는 입력 화면의 좌표다. O 이외의 모든 결과는 **차량이 아닌 위치 후보**다. V에서 뺀 위치도 통로로 확정하지 않는다. 화면 간 연결이나 영상 검출기는 포함되어 있지 않다.

## 공개 결과 검증

전체 체크아웃의 루트에서 실행한다. 첫 명령은 원자료, 인터넷, 외부 패키지 없이 동작한다.

~~~powershell
Set-Location parking_reality_view/row_completion
python -B -S check_bundle.py
python -B -m unittest discover -q
python -B render_rc.py decode
~~~

[검증기](check_bundle.py)는 선행 모듈과 자료 지문, 2,436개 방법별 집계, 8개 대비의 재표집, 표, 판정, HTML, 화면 기록과 [SHA-256 목록](../reports/row-completion/sha256sums.txt)을 확인한다. 경로 기준은 parking_reality_view이고 목록 자신만 제외한다. 제작용 --write는 기존 목록을 새로 쓰므로 검증에 사용하지 않는다. 단위 시험은 NumPy, SciPy, PyYAML을 사용한다. 전체 영상 디코딩은 FFmpeg와 ffprobe가 필요하다.

## 최소 예시

아래는 44개 격자 중 35개를 관측한 **합성** 예시다. R과 V는 실제 코드의 제안 번호다. [도식 생성기](diagram.py)에서 입력을 바꿔 다른 사례를 만들 수 있다.

~~~python
from diagram import counts
z=counts()
print(z['R'])  # [1, 2, 5, 14, 16, 27, 30, 38, 42]
print(z['V'])  # [1, 2, 14, 30, 42]
~~~

직접 입력하려면 rows.propose에 (N,4,2) 모양의 실수 배열을 넘긴다. 각 차량의 네 점은 순환 순서로 두고 첫 두 점을 잇는 선분이 차폭에 해당하게 한다. 실제 차량의 앞뒤를 구별하지 않는다. [선행 보정기](../local_metric/metric.py)는 수평 지면, 차량의 공통 길이·폭을 가정한다. 입력 부족, 보정 실패, 줄의 근거 부족 시 제안을 유보할 수 있다.

## 공개 주석부터 재현

실행 환경은 Python 3.12.10, NumPy 2.4.6, SciPy 1.17.1, PyYAML 6.0.3이다. 새 경로를 저장소 밖에 두고, [공개 수치 주석](https://zenodo.org/records/10084683)과 [참조 지도](https://github.com/MPC-Berkeley/dlp-dataset/blob/7c58963d897b072abcfe46b39eb8d6ed9f3f3ade/dlp/parking_map.yml)를 요청할 때만 네트워크를 사용한다. 선행 [MS01](../motion_sign/sources.py)과 [LM01](../local_metric/data_lm.py) 모듈이 필요하다. 이미 받은 두 주석 폴더가 있다면 내려받는 단계 대신 MS_CACHE와 LM_CACHE를 각각 해당 annotations 폴더로 지정한다.

~~~powershell
# 위와 동일한 row_completion 폴더에서 시작
$root = Join-Path $env:LOCALAPPDATA ('RC01-' + [guid]::NewGuid())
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
$env:MS_STORE = Join-Path $root 'rc'
python -B -c "from settings import *;from urllib.request import urlretrieve;f=store()/'parking_map.yml';urlretrieve(MAP_URL,f);need(digest(f)==MAP_PIN,'map')"
~~~

다운로드에는 requests가 필요하다. 내려받는 코드는 DOI와 CC0 표시, 배포 크기·MD5와 [기존 명세 1](../reports/motion-sign/inputs.json), [기존 명세 2](../reports/local-metric/inputs.json)를 점검한다. 지도는 채점 전 SHA-256을 확인한다. 영상·가중치를 내려받지 않는다. 아래 단계는 네트워크를 차단하고 저장소 밖에 예측과 집계를 생성한다.

~~~powershell
foreach ($s in 'dev','test') {
  python -B predict.py $s
  if ($LASTEXITCODE) { throw 'predict' }
  python -B measure_rc.py $s
  if ($LASTEXITCODE) { throw 'measure' }
  python -B audit_rc.py $s
  if ($LASTEXITCODE) { throw 'audit' }
  python -B -S -c "from settings import *;s='$s';need(all(read(store()/(s+'-'+k+'.json'))==get(s+'-'+k) for k in ('seal','counts','results','audit')),'reproduction')"
  if ($LASTEXITCODE) { throw 'compare' }
}
~~~

다른 수치 환경에서는 마지막 비트가 달라져 동일한 지문을 만들지 못할 수 있다. 이때 평가 단계를 강제로 통과시키거나 원래 지문을 덮어쓰지 않는다. 필요 시 같은 환경에서 별도 복제본에 재현한다.

## 화면 검증

저장소 밖의 MS_STORE를 설정한 뒤 Playwright, Edge, FFmpeg로 다음을 실행한다. 로컬 HTML만 사용한다. 영상 재생성은 글꼴과 코덱에 따라 바이트가 달라지므로 검증과 분리한다.

~~~powershell
python -B render_rc.py check
~~~

제작 명령은 별도 복제본에서만 순서대로 실행한다: python -B diagram.py, python -B -S tables_rc.py, python -B render_rc.py render. 영상 첫 장의 도식은 계산한 합성 데이터고 나머지 차트는 공개 측정값이다.
