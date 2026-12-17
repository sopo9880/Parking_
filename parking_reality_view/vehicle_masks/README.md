# VM01 · 차량별 마스크 연구 코드

[결과와 시연](../reports/vehicle-masks/README.md) · [10개 분야 점검](../reports/vehicle-masks/inventory.md) · [사전 설계](PROTOCOL_ko.md) · [비용·검산](MEASUREMENT_ko.md) · [점과 연결 대조](DIAGNOSTICS_ko.md)

앱과 추적기에서 분리된 연구 코드다. 운영 중인 주차장 설정, 주차면, 사용자 점, 시작 대수, 정답 ID를 추론에 넘기지 않는다. 사진 한 장을 원해상도 BGR로 읽고 차체마다 독립 마스크를 반환한다. 보이지 않는 영역을 채우는 3D 복원이나 카메라 간 동일성 판단은 하지 않는다.

## 1. 모델 없이 배포본 확인

이 브랜치를 체크아웃한 뒤 저장소 루트에서 다음을 실행한다. Python 3.11 이상 표준 라이브러리만으로 파일 목록과 해시, 분모, 대응 수, 두 주 기준, 시연 데이터, 검산 결과의 연결을 점검한다. 원본 사진을 다시 채점하지 않는다.

~~~powershell
python -B parking_reality_view/vehicle_masks/check_bundle.py
~~~

[오프라인 시연](../reports/vehicle-masks/index.html)은 한 파일만 저장해 브라우저에서 연다. 아래 명령은 연구 폴더를 기준으로 한다.

~~~powershell
Set-Location parking_reality_view/vehicle_masks
$env:VM01_STORE = "$env:LOCALAPPDATA/VM01-replay"
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '2'
$env:YOLO_OFFLINE = 'true'
~~~

- 추론 환경: Python 3.12.10, CUDA 지원 PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, Ultralytics 8.4.191, NumPy 2.5.2, OpenCV 5.0.0.93. 채점에는 SciPy 1.18.1과 pycocotools 2.0.11을 사용했다. 환경을 분리해 설치한다. pycocotools는 해당 Windows CPython용 바이너리 휠을 사용했다. NumPy의 향후 copy 인수 관련 경고가 있어 별도 인코딩의 교집합과도 대조했다.
- 모델 3개를 원 제작자에게서 직접 준비한다. 파일명과 SHA-256은 [data.py](data.py)의 WEIGHTS와 실제 [실험 기록](../reports/vehicle-masks/metrics.json)으로 확인한다. 모델과 현장 원본은 이 브랜치에 없다. SAM은 원본 파일을 다운로드한 뒤 **sam2.1_t.pt**라는 이름으로 보관한다. 코드의 모델 종류 선별 때문에 2.1 표기가 중요하다. 출처·사용 조건은 [검산 안내](../reports/vehicle-masks/validation.md) 참조.
- 공개 재현에는 MetaPKLot의 PKLot·CNRPark-EXT 이미지와 annotations/original/cars의 원본 압축본, NDISPark 1.0 ZIP이 필요하다. 데이터 이미지와 원본은 저장소 **밖**에서 보관한다. VM01_STORE는 비공개 작업 전용의 새 폴더로 지정한다. 각기 다른 재현 방식에 같은 출력 폴더를 지정하지 않는다.

~~~powershell
$env:VM01_Y = 'D:/research/weights/yolo26m-seg.pt'
$env:VM01_V = 'D:/research/weights/yolov8m-seg.pt'
$env:VM01_SAM = 'D:/research/weights/sam2.1_t.pt'
$env:VM01_META = 'D:/research/MetaPKLot-Dataset'
$env:VM01_NDIS = 'D:/research/ndis_park.zip'
python -B -m unittest -v test_vm01 test_diagnostics
python -B check_bundle.py --math
~~~

## 2. 내 사진 한 장에서 확인

~~~powershell
python -B single.py --input 'D:/private/original.jpg' --method C --output "$env:VM01_STORE/one-C.json"
~~~

[내 PC 확인 화면](inspect_local.html)을 파일로 열고 **위 원본과 JSON 두 개**를 지정한다. 입력 파일 SHA-256과 확인 화면의 크기가 일치해야 한다. PNG·JPEG(각 32 MiB 미만, 약 1,678만 픽셀 이하), 최근 Edge 또는 Chrome의 로컬 파일 모드를 권장한다. 다른 결과를 보려면 출력 파일명을 바꾸고 Y(기준) 또는 H(고해상도)로 실행한다. Y·H의 단독 실행에는 VM01_Y만, C에는 VM01_Y와 VM01_SAM만 필요하다. 실제 개인 사진과 JSON은 Git·외부 서버에 올리지 않는다.

출력의 boxes는 픽셀 단위 좌상·우하 좌표, masks는 같은 순서의 [x, y, 너비, 높이, 내용]이다. 내용은 잘라낸 이진 마스크를 행 방향으로 np.packbits한 뒤 zlib·base64로 저장한다. data.canvas로 원래 크기로 복원할 수 있다. 빈 마스크도 명시적으로 유지한다. **번호는 한 장 내 검출 순서**라서 다음 관측과 같은 차량이라는 뜻이 아니다.

## 3. 현장 원본 없이 공개 사진 1,818장 재현

~~~powershell
python -B public_replay.py --check-images
python -B -u public_replay.py --predict
python -B -u fingerprints.py
python -B -u link.py
python -B -u score.py
python -B -u audit.py
python -B -u diagnostics.py
~~~

1. 사진 순서를 원본 메타데이터로 재구성한다. UFPR05는 선행 pklot.py의 균등 간격 표본 256장, CNR은 마지막 8일의 1,420장, NDIS는 train·validation 142장이다. 첫 명령은 주석 폴리곤을 채점하지 않고 파일·디코딩 결과·크기·순서의 통합 해시 **1ad9df9210f059f8999f00e42ef7902ab3c9b7be09d216087f3e2e8e757f5b45**를 대조한다. 실제 연구 PC에서 원본 직접 구성과 보존 입력이 일치했다. 1,818장 전체를 두 번 추론한 것은 아니다.
2. public_replay.py는 공개 입력만 예측한다. run.py와 같은 Pipeline을 사용한다. 모든 관측은 먼저 저장한다. link.py가 이미지 주석이나 ID를 받지 않은 상태로 같은 카메라 내 시간순 제안을 별도 고정한다. score.py 이후에만 정답을 읽어 지표를 산출한다. 원래 형식 확인에서 예시 레코드를 살핀 것과 평가 전수 채점을 구분한다.
3. audit.py는 첫 마스크 판정기의 패치 교집합 구현 대신 COCO RLE와 희소 최대매칭을 쓴다. diagnostics.py는 점 위치와 ID 대조를 추가로 검산한다. metrics.json, audit.json, diagnostics.json은 VM01_STORE에 생성된다. 공개만 재현할 때는 field와 현장 타이밍이 없다. 모델·입력·GPU·라이브러리가 다르면 마스크 경계가 달라질 수 있다. 실행 시간이 포함된 개별 예측 해시는 새 실행의 산출물 식별용이지 실행 간 일치 기준이 아니다. [시간을 뺀 공개 지문](../reports/vehicle-masks/public-fingerprints.json)은 각 조건에서 입력 픽셀 해시, 원래 예측 상자, 화소 경계와 압축 전 비트를 순서대로 대조한다. R은 상자만으로 결정된다. 비트 일치와 별개로 groups, comparisons, uncertainty, gate도 비교한다.
4. 다른 모델로 실험하려면 별도 디렉터리와 규약을 사용한다. 기존 원장을 바꾸거나 해시 검사를 끄지 않는다.

## 4. 원래 3패널 묶음이 있는 연구 PC

공개만 재현할 경우 이 단계는 필요 없다. 선행 [parking_detector](../parking_detector/README.md)의 public-private.bin, public-private.json, site-private.bin, site-private.json을 가리킨다. 입력 파일의 기존 해시를 먼저 검사한다. 순서가 다른 원본이나 새 영상에는 그대로 적용되지 않는다.

~~~powershell
$env:VM01_STORE = "$env:LOCALAPPDATA/VM01-full-replay"
$env:VM01_INPUTS = "$env:LOCALAPPDATA/ParkingDetectorQuality"
python -B -u run.py
python -B -u fingerprints.py
python -B -u link.py
python -B -u score.py
python -B -u audit.py
python -B -u diagnostics.py
python -B -u single.py --benchmark
~~~

run.py는 평가에서 제외한 시각 대조 사진과 검은 프레임으로 예열한다. 진행 중 중단되면 같은 폴더에서 동일 명령을 다시 실행한다. 보존 패킷의 입력 키·픽셀과 모델·코드·환경을 대조하며, 완료한 패킷을 무단 대체하지 않는다. 완료 후 lock.json은 전체 패킷 해시를 순서대로 연결한 값에 결합된다. 후속 분석은 봉인 불일치 시 중지한다. 초기 봉인 전에는 로컬 파일을 신뢰하므로, 다른 사람이 바꾼 폴더에서 재개하지 않는다.

## 5. 시연 화면 검사

별도 일반 Python 환경의 Playwright와 Microsoft Edge, FFmpeg 및 ffprobe가 있는 PC에서 실행한다. GitHub나 웹 서버를 호출하지 않는다. 아래 명령은 새 배포본을 만들지 않으며 필요한 미리보기만 저장소 밖에 둔다.

~~~powershell
python -B test_view.py
python -B render.py
~~~

render.py --render와 check_bundle.py --write는 작성자가 검토한 배포 자료를 만들 때만 쓴다. 검증용 실행에는 붙이지 않는다. 시연 숫자는 저장된 집계에 결합되며, 움직이는 두 자동차는 원본 화소가 아닌 설명용 도형이다.

## 6. 본편과 분리한 추가 카메라 재현

[고해상도 재판독 설계](BRIDGE_ko.md) · [예측](bridge.py) · [검산](bridge_score.py) · [결과](../reports/vehicle-masks/bridge.json)

본편 공개 전용 또는 전체 원장 생성이 먼저 필요하다. VM01_STORE는 앞에서 사용한 폴더를 그대로 유지한다. 사진은 MetaPKLot의 PUCPR·UFPR04 두 카메라 자료이며, 원본 압축본은 [bridge.py](bridge.py)의 SETS와 SHA-256이 일치해야 한다. 모델을 학습하지 않고 H와 E를 사용한다. M은 E를 전부 계산한 뒤 예측 상자의 기하 조건만으로 일부를 선택한다.

~~~powershell
python -B -m unittest -q test_vm01 test_diagnostics test_bridge
python -B bridge.py --check-inputs
python -B -u bridge.py --predict
python -B -u bridge_score.py
python -B check_bundle.py --math --sensitivity
~~~

`bridge.py --predict`는 이전 원장의 1,818장과 새로운 512장의 중복을 먼저 확인한 다음 선택한 화면에만 추론한다. 예측은 VM01_STORE/bridge 아래에 보존된다. 부록 B는 본편 카메라에서 얻은 미세 조정이 아니라 [별도 규약](BRIDGE_ko.md)으로 정한 결합 방법의 전이 대조다. 다른 장치에서는 수치 연산 때문에 마스크가 달라질 수 있다. 현장 측정을 포함하는 전체 원장이 있는 경우에만 아래 명령을 추가한다.

~~~powershell
python -B -u bridge.py --benchmark
~~~

check_bundle.py는 저장소에 들어 있는 공개 배포본을 검사한다. `--math`는 NumPy·OpenCV 환경에서 날짜 및 접두사로 묶은 2만 회 재표집을 다시 계산한다. `--sensitivity`는 카메라·날짜 한 묶음 제외와 예측 수의 F1 상한을 출력한다. 사용자가 새로 생성한 원장의 비교는 모델·입력 해시를 먼저 맞춘 뒤 각 로컬 집계 파일의 조건별 값과 공개본을 직접 대조한다. 새 실행의 지연 차이만으로 정확도 차이라고 판단하지 않는다.
