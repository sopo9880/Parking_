# 차량 검출기부터 교체한 세 CCTV 검증

[한국어 결과](../reports/parking-detector/README.md) · [모델과 자료를 정한 규약](PROTOCOL_ko.md) · [다중 카메라 대조](TRANSFER_ko.md) · [화질 대조](QUALITY_ko.md) · [YOLO26 헤드 확인](HEAD_ko.md)

## 범위

기준은 `ba36dbe`다. 이 폴더는 별도의 연구 코드다. 원래 운영 프로그램·추적기·규칙·인간 검증 도구는 실행 경로에서 변경하지 않는다. 학습과 추론은 로컬에서 수행한다. CCTV, 개별 상자, 봉인 원본, 학습한 가중치는 게시하지 않는다. 사람의 위치·수량 기록은 채점에서만 읽는다. 자료가 없는 새 PC에서는 게시 지표를 검산하고 보고 화면을 재생할 수 있다. 현장 재현에는 기존 비공개 캐시와 원본이 있는 연구 PC가 필요하다.

## 준비

Windows PowerShell에서 이 디렉터리로 이동한다. 연구 환경은 Python 3.12.10, CUDA 12.8, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, Ultralytics 8.4.191, OpenCV 5.0.0.93, NumPy 2.5.2, SciPy 1.18.1, psutil 7.2.2, nvidia-ml-py 13.615.71, requests 2.34.2다. [실제 자원 기록](../reports/parking-detector/compute.json)에 모델별 실행 설정과 가중치 해시가 있다. NVIDIA 디코딩이 가능한 FFmpeg 및 ffprobe, CUDA GPU가 필요하다. 훈련은 BF16, 검출은 YOLO FP16과 RF-DETR의 FP16 자동 혼합 정밀도를 사용했다.

```powershell
$slot = "$env:USERPROFILE/OneDrive/Desktop/parking_slot_engine"
$py = "$slot/user_data/autonomous_research/venv/Scripts/python.exe"
$env:PARKING_DETECTOR = "$env:LOCALAPPDATA/ParkingDetectorQuality"
$env:PYTHONIOENCODING = "utf-8"
$env:OMP_NUM_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "1"
$lab = $env:PARKING_DETECTOR
```

- `PARKING_V8M`은 원본 `yolov8m.pt`를 가리킨다. 기본은 위 $slot 바로 아래다. `PARKING_METAPKLOT`은 `$slot/user_data/datasets/metapklot_cnr/upstream_full`을 기본으로 사용한다. PKLot 원본 이미지 트리와 `annotations/original/cars/PKLot`이 필요하다. CNR을 재지정할 때는 `PARKING_CNR_ROOT`도 그 아래 CNRPark-EXT와 일치시킨다.
- 공통 준비물은 [세 카메라 기록](../clock_geometry/README.md), [위치 대조](../overlap_evidence/README.md), [화면 검증](../view_witness/README.md), [NDISPark](../vehicle_evidence/README.md), [직전 실험](../position_preservation/README.md)의 봉인 캐시다. 원본의 경로는 기존 디코더 로그 또는 `CLOCK_VIDEO`에서만 읽는다. 해시 불일치 시 원본을 교체하거나 데이터가 없는 상태를 0으로 채우지 않는다.
- 기본 venv와 분리하기 위해 RF-DETR 라이브러리만 `$lab/hf`에 설치한다. 공개 모델 다운로드 및 의존성 설치는 영상 데이터가 없는 별도 단계다. 네트워크가 필요한 공개 가중치만 미리 얻는다. 나머지 단계는 Python의 외부 소켓 연결을 차단한다. 모델이 이미 있으면 다운로드 단계 자체를 생략할 수 있다.

```powershell
uv pip install --python $py --target "$lab/hf" --no-deps "transformers==5.27.1" "safetensors==0.8.0" "tokenizers==0.23.3" "regex==2026.12.10" tqdm colorama hf-xet typer click shellingham rich markdown-it-py mdurl pygments annotated-doc "einops==0.8.2" "timm==1.0.32"
uv pip install --python $py --target "$lab/hf" "httpx2==2.18.1" "huggingface-hub==2.7.0"
& $py weights.py
```

## 실행 순서

1. `& $py -m unittest -q test_protocol`으로 계수 오류 상쇄, 상자 교체, 일대일 배정, 동률 기준과 자료 분리 검사를 실행한다.
2. `& $py run_study.py inputs`가 공개 사진과 로컬 영상을 검사한다. 10초 격자 및 위치 검증 시각은 별도 메타데이터로만 보관한다. 입력 파일은 모델 코드에 이미지 배열만 전달한다. 해시 중복과 PTS 불일치는 중단 조건이다.
3. `& $py run_study.py train`이 D, E, F를 차례대로 학습한다. 훈련 종료 지점은 각 조건 마지막 epoch다. 모델 파일은 원본 모델의 검출 구조를 재구성해 읽는 상태 사전이다. 학습 중 검증용 정답으로 가중치를 선택하지 않는다.
4. `& $py run_study.py predict`가 전체 화면 검출 뒤 열화 대조를 실행한다. 위치 그래프에서 사용 가능한 자동 후보와 묶음을 계산하고 원본, 열화 및 위치 출력 파일의 SHA-256을 묶어 `observations-seal.json`에 기록한다. 개별 기호나 모델 시간순은 선택과 무관하다. 기존 첫 A 실행과 비교한 기록은 해당 보존 파일이 있을 때만 생성된다.
5. `& $py run_study.py grade`가 봉인을 검사하고 차량 상자, 과거 수량 및 제한된 위치 기록을 대조한다. 주 후보 선정 함수는 공개 자료만 받는다. 시험 전체는 `& $py run_study.py all`로도 실행 가능하다. 이미 완료한 단계는 출력이 검증된 경우에 재사용한다. 신규 실험은 저장 폴더를 바꿔 진행한다. GPU 연산 및 라이브러리 차이로 학습 후 해시가 달라질 수 있다.
6. `& $py run_study.py release`로 집계 표와 HTML만 내보낸다. 영상은 별도 Python 환경에서 `py -3.12 demo.py`로 만든다. 이때 Playwright와 Microsoft Edge가 필요하다. `py -3.12 demo.py --check`는 녹화 없이 화면만 검사한다. 보고서 본문은 해당 실행에 맞춰 별도 검토한다. `py -3.12 check_bundle.py`는 원본 사진, GPU, Python 외부 패키지 없이 게시본만 검산한다.

## 재현 시 해석

- `adapt.py`는 검출 구조를 한 클래스로 바꾸고 세 스케일의 마지막 분류 가중치와 편향을 COCO car 채널에서 옮긴다. 백본 10개 모듈과 내부 정규화 통계는 고정한다. COCO의 다른 차종을 잃는 효과도 포함하므로 A에서 car만 남긴 사후 대조를 보고했다. 합성 열화에 쓴 밝기 감마는 0.8~1.25, JPEG 품질은 50~85다. 확대 시 원래 면적의 25% 이상 보이며 가로와 세로가 각각 2픽셀 이상인 학습 상자만 사용한다.
- `direct.py`의 YOLO26 B는 `nms=False`를 명시한다. 기본 일대다 출력은 `head_control.py`에 따로 두었다. RF-DETR은 RGB와 공식 전처리, 상위 300개 설정을 사용한다. 동일한 신뢰도 하한이 같은 오탐률을 보장하지 않는다.
- `detector_score.py`는 위치와 수량을, `transfer_score.py`는 실제 세 카메라의 자동 위치 그래프와 현장 표본을 대조한다. `retention.py`는 공통 화질 열화를 평가한다. `evidence.py`는 이전 667개 미검출 및 카메라 의존성을 분석한다. `recount.py`는 별도 희소 그래프 최대 매칭, 원시 수량 CSV, 합집합 연결 검산을 수행한다.
- 운영 후보를 바꾸거나 데이터셋 및 모델을 재배포하지 않는다. 출처 및 버전과 활용 조건은 [검증 문서](../reports/parking-detector/validation.md)에 정리했다.
