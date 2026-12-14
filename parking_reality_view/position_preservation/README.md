# 원본 차량 위치를 보존하는 세 카메라 관측 비교

[실험 보고서](../reports/position-preservation/README.md) · [사전 검증 조건](PROTOCOL_ko.md) · [해상도 대조](RESOLUTION_ko.md) · [다른 카메라의 기여](PEERS_ko.md)

사진을 나누어 추가 차량 상자를 찾되 원래 관측을 교체하지 않는다. 세 실제 카메라 결합 실험은 기존에 검출 결과만으로 만든 카메라별 반복 위치와 화면 간 대응을 재사용한다. 공개 입력의 비교용 프로그램이다. 운영 코드나 현대 현장 녹화, 사람 검증 원장에 접근하지 않는다.

## 가장 간단한 확인

저장소를 받은 후 아래 경로에서 Python 표준 라이브러리만으로 공개 집계를 검사할 수 있다. 전체 경로를 보존한 채 `../reports/position-preservation/index.html`을 로컬 브라우저에서 열면 인터넷 연결 없이 방법과 자료를 바꿔 볼 수 있다. 단일 HTML 파일만 내려받아도 비교가 된다.

```powershell
Set-Location parking_reality_view/position_preservation
python check_bundle.py
```

## 검출부터 재현할 때

입력 파일은 공개 자료를 사용한 앞선 연구의 연구 PC 보관본이다. 이 브랜치에는 사진과 상자별 기록이 없다. 같은 버전의 봉인 기록이 없으면 수치 일치 검사를 중단한다. 모델을 다시 실행하면 부동소수점, GPU, 실행 시간과 파일 해시가 다를 수 있다. 같은 설정의 재실행과 기존 결과의 해시 검증은 구분해야 한다.

|환경 변수|내용|
|---|---|
|`PARKING_PRESERVE`|저장소 밖의 독립 작업 폴더. 기본값은 `%LOCALAPPDATA%\ParkingPositionPreservation`|
|`PARKING_V8M`|YOLOv8m 가중치. SHA-256 `5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5`|
|`PARKING_CNR_ROOT`|`camera1`부터 `camera9`가 있는 CNRPark-EXT 폴더. 상위에 MetaPKLot `annotations`가 있어야 한다|
|`CLOCK_GEOMETRY`|[다일 위치 실험](../clock_geometry/README.md)의 [보관본 5종](../view_witness/predict.py)과 `public-cnr` 평가 파일|
|`PARKING_EPFL_ARCHIVE`|[관측 연구](../temporal_overlap/README.md)의 `epfl-detections-local.json`과 `public/epfl-images.zip`, `public/multiclass_ground_truth.zip`|
|`PARKING_VEHICLE_EVIDENCE`|[직전 실험](../vehicle_evidence/README.md)의 NDISPark 미해제 ZIP과 봉인 출력. `seal.json` SHA-256 `faedcef86bb039159b99f5742b3da57c4ea2d75711a081ba3d691b76701f6027`|

기존에 입력이 배치된 PC에서는 기본값을 쓴다. 검출 환경은 Windows, RTX 5060 Ti, Python 3.12.10, PyTorch 2.11.0+cu128, Ultralytics 8.4.191, OpenCV 5.0.0, NumPy 2.5.2와 SciPy, psutil을 사용했다. 브라우저 실험은 Playwright를 쓸 수 있는 별도 Python 3.12와 Edge, FFmpeg, ffprobe가 필요하다.

```powershell
$env:YOLO_OFFLINE='true'
$env:HF_HUB_OFFLINE='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='2'
python -m unittest -q
python acquire.py
python startup_check.py
python decisions.py
python evaluate.py
python stress.py
python resample.py
python score_scale.py
python peers.py
python recount.py
python publish.py
python reference_check.py
py -3.12 demo.py
python check_bundle.py --write
python check_bundle.py
```

1. `acquire.py`와 `resample.py`는 공개 자료만 로컬에서 추론한다. 각각 사진별 JSON을 임시 경로에 쓴 뒤 교체한다. 중단 후 같은 명령으로 이어가며 봉인이 있으면 해당 출력을 다시 만들지 않는다. `startup_check.py`는 첫 사진의 검출 좌표, 점수, 클래스를 검산한다. 사전 가동 전후의 차이만 기록하며 원자료를 바꾸지 않는다.
2. `preserve.proposals(size,native,crops,layout)`는 영상 폭·높이, 원본의 `[x1,y1,x2,y2,score,class]`, 좌표계가 조각 안인 상자 목록 3개와 원본상의 가로 시작·끝, 조각의 폭·높이 순서로 받는다. 원본 픽셀과 충돌을 고려해 보완 후보와 지지 조각을 반환한다. `displayed`는 원본을 순서까지 유지한다. `decisions.py`가 실제 세 카메라 위치와 보완 조합을 주석 없이 만들고 결과를 봉인한다.
3. `evaluate.py`가 봉인을 검증한 뒤에만 위치 및 차량 주석을 읽는다. `rate.py`는 원본 배정을 고정하는 평가, `three.py`는 실제 화면 조합 평가다. `stress.py`, `score_scale.py`, `peers.py`와 `reference_check.py`는 사후 진단용이다. `recount.py`는 다른 방식으로 개수와 최대 배정 결과를 검산한다. 검증에는 Python 최적화 옵션을 쓰지 않는다.
4. `publish.py`는 공개할 집계 다섯 종과 CSV, 화면을 만든다. `demo.py --check`는 재촬영 없이 검사하고 옵션을 생략하면 실제 집계 화면과 MP4를 다시 만든다. `check_bundle.py --write`는 의도적으로 집계를 다시 생성했을 때만 해시 목록을 갱신한다. 기존 결과를 검증할 때는 옵션 없이 실행한다.

## 자료와 저작자

- [CNRPark-EXT](https://cnrpark.it/) · [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). 공식 주차 위치 및 상태와 [MetaPKLot의 고정 버전](https://github.com/DSBD-Research/MetaPKLot-Dataset/tree/9218800c4eb2b7c1b17b51c8cdb07ad51686f8a2) 차량 주석은 채점 전용이다.
- [Multi-view Multi-class Detection dataset](https://www.epfl.ch/labs/cvlab/data/data-multiclass/) © CVLab – EPFL. 연구 목적에 한정한다. G. Roig, X. Boix, H. Ben Shitrit, P. Fua, [Conditional Random Fields for Multi-Camera Object Detection, ICCV 2011](https://doi.org/10.1109/ICCV.2011.6126289).
- Luca Ciampi, Carlos Santiago, Joao Costeira, Claudio Gennaro, Giuseppe Amato. [NDISPark 1.0](https://doi.org/10.5281/zenodo.6560823), [ODC Attribution 1.0](https://opendatacommons.org/licenses/by/1-0/), [VISAPP 2021](https://doi.org/10.5220/0010303401850195).
- 원본 사진·주석 데이터베이스·가중치를 재배포하지 않는다. 모델 사용 조건은 별도로 유지한다. [게시 원칙](../ARTIFACT_PUBLICATION_ko.md)
