# 세 화면에서 차량 수와 위치를 함께 확인하기

[검증 결과](../reports/vehicle-evidence/README.md) · [사전 조건](PROTOCOL_ko.md) · [위치와 중복 채점법](SCORING_ko.md) · [오차 분리](DIAGNOSIS_ko.md)

공개된 주차장 사진에서 차량의 위치를 검출하고, 동일한 원본을 세 조각으로 나눈 통제 조건에서 어느 차량을 한 번만 세었는지 검사한다. 사람이 주차면이나 겹치는 지점을 입력할 필요가 없다. 실제 세 CCTV의 촬영 방향이나 3차원 좌표를 복원하는 도구가 아니다. 현대 현장 녹화, 기존 Work 원장, 운영 서버, 인간 검증 프로그램 또는 외부 추론 서비스에 연결하지 않는다.

## 실행 환경과 입력

1. [NDISPark 1.0](https://zenodo.org/records/6560823)의 `ndis_park.zip`을 로컬 시험 폴더에 둔다. 압축을 풀지 않는다. 배포처 MD5는 `2825a2403794d233c278e2532d061359`이다. 소프트웨어가 자동으로 내려받지 않는다.
2. [이전 연구와 같은 CNRPark-EXT 전체 사진](../clock_geometry/README.md) 4,073장은 중복 점검 전용이다. `camera1`부터 `camera9`까지 담긴 폴더를 지정한다. 이 사진과 사람 주석은 검출기 입력에 섞이지 않는다.
3. 기존 YOLOv8m의 SHA-256은 `5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5`다. Ultralytics의 사용 조건은 그대로 적용된다. 모델과 데이터 파일은 소스에 포함하지 않는다.
4. CUDA를 쓰는 Python 3.12 환경에서 NumPy, SciPy, OpenCV, psutil, PyTorch, Ultralytics를 사용한다. 수치 라이브러리와 GPU 버전은 [실행 기록](../reports/vehicle-evidence/metrics.json)에 있다. 비교 화면을 재촬영할 때만 Playwright, Edge, FFmpeg 및 ffprobe가 필요하다.

아래 예시에서 폴더 세 곳을 실제 파일 경로로 바꾼다. 이미 시험 자료가 배치된 연구 PC에서는 변수 세 줄을 생략하면 기본 경로가 적용된다. `PARKING_VEHICLE_EVIDENCE`의 Windows 기본값은 `%LOCALAPPDATA%\ParkingVehicleEvidence`다. 다른 조건으로 실행할 때는 별도 폴더를 쓴다.

```powershell
Set-Location parking_reality_view/vehicle_evidence
$env:PARKING_VEHICLE_EVIDENCE = 'D:\public-park\lab'
$env:PARKING_CNR_ROOT = 'D:\public-park\CNRPark-EXT'
$env:PARKING_V8M = 'D:\models\yolov8m.pt'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '2'
python -m unittest -q
python inventory.py
python predict.py
python verify.py
python score.py
python diagnose.py
python audit.py
python failures.py
python publish.py
py -3.12 demo.py
python check_bundle.py
```

- `inventory.py`는 기존 사진과 중복 여부를 조사한다. 기존 색인이 있을 때만 `--use-index`를 추가한다. ZIP이 없을 때는 기존 색인까지만 생성한다.
- `predict.py`는 사진별로 입력 원본과 검출 결과 해시를 기록한다. 중단하면 같은 폴더에서 이어 실행한다. 모든 결과가 봉인되면 같은 명령으로 덮어쓰지 않는다. 이미 봉인된 출력은 `verify.py`로 먼저 검증한다. 추론 비용은 GPU 워밍업과 체크포인트 입출력을 제외한 사진별 시간이며 재개 후에도 전체 사진의 시간을 합친다. 전체 프로그램 경과 시간으로 혼동하지 않는다.
- `registration.py`는 서로 다른 세 화면의 픽셀로 검증 가능한 변환을 찾는다. 회전·등방 축척·평행 이동만 다룬다. 양방향 3픽셀 잔차, 학습·보류 각각 과반 이상, 두 축 모두 유효한 지지를 요구한다. 같은 픽셀 중복은 버리며 48픽셀 셀로 구역을 나눈다. 대응의 좁은 축 표준편차가 8픽셀 미만이면 거부한다. 세 쌍 모두 있으면 순환 모서리 오차가 긴 변의 1% 이하여야 한다. 두 쌍만 있으면 간접 변환은 위치 표시용으로만 쓴다.
- `fuse.triplet(images, detections)`에는 BGR 영상 3장과 각 영상의 `[x1,y1,x2,y2]` 상자만 제공한다. 출력은 화면 0 기준 상대 위치, 원 검출 참조와 경쟁 여부다. 같은 평면이라는 가정이 성립하지 않는 실물 CCTV를 이 호출로 합치지 않는다.
- `score.py`는 전체 봉인 검증 후에만 정답을 연다. `diagnose.py`는 실제 잘랐던 위치를 아는 사후 진단이다. 검출과 원래 결합 결과를 그대로 남긴다. 추론과 평가 결과는 각각 `predictions`, `scored-local.json`에만 담는다. 사진별 기록을 내보내지 않는다.

## 검증과 공개

`audit.py`는 위치와 수량을 다시 계산한다. `failures.py`는 채점 결과를 확인한 뒤 크기별 득실과 오합병을 조사한다. `publish.py`는 촬영 자료를 제외하고 합계만 내보낸다. `demo.py`는 이 집계 화면을 로컬 Edge에서 실행하고 6개 화면과 MP4를 만든다. `--check`는 파일을 교체하지 않는 브라우저 검사다. `check_bundle.py`는 공개 파일만으로 숫자와 파일을 검산한다. `python -m unittest`는 실험 폴더에서 실행하며 영상과 정답 파일 없이도 26개 검사를 수행한다.

## 출처

Luca Ciampi, Carlos Santiago, Joao Costeira, Claudio Gennaro, Giuseppe Amato. [Night and Day Instance Segmented Park (NDISPark) Dataset, 2022](https://doi.org/10.5281/zenodo.6560823), [Open Data Commons Attribution v1.0](https://opendatacommons.org/licenses/by/1-0/). 같은 저자들의 [Domain Adaptation for Traffic Density Estimation, VISAPP 2021](https://doi.org/10.5220/0010303401850195)을 참조했다. 이전 입력 중복 검사는 [CNRPark-EXT](https://cnrpark.it/)의 사진을 사용한다. 원본 데이터베이스는 재배포하지 않는다.
