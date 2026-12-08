# Parking Reality View 연구 79 — 자동 캘리브레이션과 이동 궤적

2026-12-08 · 연구 78 `b2e13a9`에서 분기 · `research/parking-reality-view-79`

## 결과

세 CCTV에서 자동 카메라 파라미터와 높이를 1로 둔 **상대 지면 후보**를 얻었다. 세 곳 모두 검증 상대 좌표로 승격하는 조건을 통과하지 못했다. 카메라별 실험 공간과 전체 표본 영상, 18초 동시 재생 MP4, 포인트 클라우드, 후보 탑뷰를 생성했다. 검증 공간은 `UNKNOWN`이다. 카메라 간 원점·축·척도와 미터 좌표는 미확정이다.

## 연구 78의 재검토

검증에는 480×270 패널의 129,600픽셀이 있었다. 아래 IoU의 분자는 두 구간의 바닥 후보 교집합이며 분모는 양쪽에서 관측 조건을 통과한 픽셀 안의 바닥 마스크 합집합이다. 공통 관측 범위는 합집합과 별개의 값이다.

| CCTV | 공통 관측 픽셀 | 분할 바닥 마스크 VAL1 / VAL2 전체 픽셀 | 공통 영역 C 마스크 교집합 / 합집합 | C IoU / D IoU |
| --- | ---: | ---: | ---: | ---: |
| 1 좌상 | 109,565 (84.5%) | 100,282 / 99,640 | 99,416 / 99,870 | 0.995 / 0.986 |
| 2 좌하 | 91,611 (70.7%) | 74,356 / 73,928 | 73,655 / 73,887 | 0.997 / 0.992 |
| 3 우하 | 96,485 (74.4%) | 69,006 / 69,581 | 68,642 / 68,761 | 0.998 / 0.577 |

좌상의 방사형 램프 도색은 독립적인 주차장 두 축을 뒷받침하지 않았다. 하단 두 패널에서는 통로 중앙 외의 주차선이 차체에 가려지고, 반사와 모아레가 긴 직선을 끊거나 다른 경계를 만들었다. 기둥 벽면의 일부는 보이지만 지지되는 수직선 후보가 각 구간에서 0~1개였다. 천장 곡선과 벽의 명암 경계에는 CCTV 렌즈, 촬영 모니터와 구조물 자체의 효과가 함께 있다. 높은 마스크 IoU는 해당 설치에서의 시간 재현성이다. 바닥 정답과 물리 좌표는 측정하지 않았다.

## 고정 실험 조건

- `protocol.json`을 실행 전에 `2936232`로 기록했다. DEV1 0–295초, DEV2 300–590초, VAL1 650–915초, VAL2 940–1229초를 독립 비교했다. GeoCalib 핀홀을 투영 기준으로 고정했다. 방사왜곡·크롭·화면비 변형 및 Perspective Fields는 교차 확인용이다. 검증 결과를 보고 모델이나 문턱값을 바꾸지 않았다.
- 원본 20분 30.792초에서 첫 1230.5초를 2fps로 표본화해 2,461개 모니터 프레임과 카메라별 2,461개 패널을 얻었다. FFmpeg CUDA로 HEVC를 디코드했고, 연구 77에서 검출한 모니터 격자를 적용했다. 카메라 영상의 합성 캡처가 원본 CCTV 파일을 대체한다는 의미는 아니다.
- ByteTrack은 카메라마다 독립적으로 실행했다. 차량 접지 후보는 YOLOv8n-seg의 보이는 차체 하단 마스크에서 얻었다. 프레임 가장자리에 잘린 차량과 근거가 작은 마스크는 접지 후보를 비웠다. 타이어 접점·차체 방향·물리 차량 동일성의 정답은 없다. 2Hz 위치에 관측 사이 점을 넣지 않았다.
- 움직임 단서는 연속 관측 7개 이상, 18px 이상 변위, 정규화 전 직선 잔차의 p90 2.7px 이하 등을 요구했다. 중간 검출 누락, 큰 위치·크기 변화, 진행 반전은 직선 근거에서 제외했다. 한 추적 ID의 여러 조각은 소실점 추정에서 한 번만 투표했다. 그린 직선은 이미지에서 적합한 기하 모델이다. 회전 및 정차 시작·이탈은 관측 후보이며, 후진 기어·실제 주차면 경계는 판별하지 않았다.
- 기존 주차면 좌표나 사람 차량 정답 파일은 실험에서 열지 않았다. 현장 영상 및 출력은 로컬에 저장했다. 모델 다운로드는 공개 코드·가중치를 받는 데만 사용했다.

## A–F 비교

| 방식 | 측정 및 결과 |
| --- | --- |
| A · 정적 선분 | 연구 78의 독립 구간 결과를 같은 구획에서 재사용했다. 좌상의 두 선분 방향은 분리 검증 실패, 좌하·우하는 소실 방향 두 개를 구성하기에 부족했다. |
| B · AI 캘리브레이션 | GeoCalib 핀홀·단일 방사 계수 모델과 Perspective Fields 비중심 주점 모델을 카메라당 16개 시점에서 실행했다. 각 모델의 48/48 호출에서 유한한 파라미터를 얻었다. 현장 물리 정답과의 일치는 미검증이다. |
| C · 이동 궤적 | 4구간의 직선 조각은 좌상 42, 좌하 6, 우하 18개다. VAL1/VAL2는 각각 좌상 6/3, 좌하 0/4, 우하 1/8개다. 두 독립 이동 방향 검증을 통과한 구간은 없었다. 좌상 DEV1에서 학습용 ID 3개로 소실 후보 하나를 만들었지만 분리한 ID 2개 중 방향 조건을 통과한 것은 1개였다. 이 두 ID의 이미지 끝점 편차는 10.58px, 4.17px였다. 차량 추적 ID 스위치와 실제 위치 오차는 미검증이다. |
| D · 정적 구조 교차 검증 | 기둥 분할 주변의 수직선과 C 바닥 마스크 내부 선분을 찾았다. 검증 바닥 선분 수는 좌상 55/53, 좌하 16/14, 우하 7/11개다. 도색과 음영을 구분한 정답은 없으며 기둥 근거가 부족해 독립 수직 방향이나 주차선 평면을 확정하지 않았다. |
| E · 깊이와 내부 파라미터 | 연구 78의 V2와 DA3 원시 상대 역깊이를 GeoCalib의 K로 역투영했다. 공간 블록을 홀드아웃해 RANSAC 평면 내점과 법선 일치를 비교했다. VAL1/VAL2에서 AI 중력과 DA3 법선의 차이는 좌상 13.0°/15.1°, 좌하 2.8°/1.6°, 우하 57.9°/39.5°였다. V2의 차이는 각각 4.6°/4.2°, 5.0°/4.8°, 2.7°/2.3°였다. K와 분할 마스크를 공유하므로 두 깊이 모델과 B를 각각 독립 표결로 계산하지 않았다. |
| F · 복합 판정 | 합성 정답 통과, 시간 구간별 AI 안정성, 움직임 방향 두 개, 독립 기둥 방향, 깊이 법선, 공통 바닥 관측의 결합 조건을 적용했다. 세 카메라 모두 `RELATIVE_CANDIDATE`. 좌하는 깊이 조건을 통과했으나 시간별 투영·움직임·기둥 조건은 충족하지 못했다. |

### 검증 구간의 캘리브레이션 차이

| CCTV | GeoCalib fy VAL1 → VAL2 | GeoCalib 수직 FOV | Pitch / Roll VAL1 → VAL2 | 중력 차이 | 상대 지면 가설 간 거리 p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 좌상 | 652 → 603px | 23.45° → 25.23° | −15.0°/−1.8° → −15.2°/−1.5° | 0.49° | 0.115 / 1.000 높이 |
| 2 좌하 | 661 → 733px | 23.10° → 20.88° | −13.1°/−1.1° → −12.2°/−2.0° | 1.16° | 0.277 / 0.588 높이 |
| 3 우하 | 542 → 634px | 28.00° → 24.06° | −5.5°/1.3° → −5.3°/1.5° | 0.48° | 0.582 / 0.819 높이 |

같은 영상 픽셀을 두 모델 가설로 투영한 시간적 차이다. 카메라 높이가 단위이며, 0.30 높이의 p95 기준을 세 패널 모두 넘었다. 구간마다 같은 지면 모서리를 물리 정답으로 찍어 얻은 오차와 구분한다. 실제 현장 지면 점을 이용한 영상 재투영 오차는 미검증이다.

GeoCalib는 주점을 중앙으로 둔다. 검증 시점의 Perspective Fields 비중심 모델은 좌상에서 cx 306~318px, 좌하 267~273px, 우하 229px 부근을 추정했다. 동일 VAL1/VAL2의 fy는 각각 415/404px, 552/500px, 396/394px였다. 모델별 FOV 정의도 비중심인 경우 다를 수 있다. 주점이 실제로 이동했다거나 한 모델이 물리적으로 더 정확하다고 확정할 수 없다. 의도적으로 제어한 12% 왼쪽 크롭에서 재환산 후에도 우하의 fy가 최대 약 39% 변했고, 15% 가로 압축에서 좌하의 fy가 약 23% 변했다. 모델의 중앙 주점 가정과 이미지 전처리에 민감하다는 관측이다.

별도로 실행한 GeoCalib의 단일 방사 모델은 네 구간 전체에서 좌상 k1 −0.410~−0.221, 좌하 −0.351~−0.210, 우하 −0.272~−0.159를 출력했다. 이는 보정 패널의 유효 모델 계수다. 호모그래피를 거친 모니터의 잔차 왜곡과 CCTV 렌즈를 분해할 원본 CCTV 영상이 없다. 프레임별 focal, fov, pitch, roll, 중력 벡터, 수평선과 GeoCalib의 모델 내부 불확실성은 `calibration.json`에 저장했다. 예를 들어 VAL2 fy 내부 불확실성 중앙값은 좌상 84.3px, 좌하 217.6px, 우하 203.3px였다. 이는 현장 검증 오차가 아니다.

## 합성 정답과 공간 표현

OpenCV의 독립적인 `projectPoints`로 알려진 높이 2.7, 오프센터 주점 (258,117), 비등방 초점, 카메라 회전과 방사왜곡 `k1=-0.085`가 있는 주차장 점·선을 렌더링했다. 보이는 정답 점 93개의 상대 지면 좌표 최대 오차는 **2.93×10⁻⁸ 카메라 높이**, 재투영 최대 오차는 **4.25×10⁻⁶px**였다. 주점을 중앙으로 잘못 두었을 때 정답 대비 좌표 오차 중앙값은 **1.47 카메라 높이**, 왜곡만 무시했을 때 **0.0168 카메라 높이**였다. 이 시험은 카메라 파라미터를 알고 있을 때의 변환 구현을 검증한다. 별도 합성 테스트에서 두 알려진 실제 세계 이동 방향과 홀드아웃 궤적 재투영도 검증했다. 현장 모델 추정 오차와 새 장소 일반화의 근거는 별도로 남겼다.

실험 지면은 모델의 중력에 직교하고 카메라 발밑을 원점으로 삼은 평면이다. 실제 램프는 그 가정을 위반할 수 있다. 수평선 근처와 카메라 뒤쪽은 투영하지 않았다. VAL2에서 실제 관측 조건과 영상 바닥 마스크를 동시에 사용한 투영 후보 비율은 좌상 76.9%, 좌하 57.0%, 우하 48.1%다. 마스크 영역 비율을 세계 지면 면적 비율로 환산하지 않았다. 깊이 포인트 클라우드는 별개의 카메라 로컬 깊이 척도에 있으며 높이 1의 지면 뷰 및 다른 CCTV와 통합하지 않았다.

18초 동시 재생은 카메라별로 이동 조각이 있는 예시를 자동 선택했다. 각 카메라의 VAL2 파라미터로 고정한 실험 공간에 영상 전체의 표본 ID와 접지 후보를 표시한다. 출처 시각, 2fps 표본을 화면에 표시하고 8fps 인코딩에서 사이 프레임은 마지막 실제 표본을 유지한다. 움직임의 방향 표시는 차체가 향한 방향으로 해석할 수 없다. 전체에서 투영 가능한 접지 관측은 좌상 5,065건, 좌하 3,392건, 우하 1,922건이었다. 한 차량 ID가 여러 번 관측되므로 차량 수와 다르다.

## 실행 환경과 시간

| 단계 | 경과 | PyTorch 최고 할당 / 예약 |
| --- | ---: | ---: |
| 2,461프레임 디코드, 패널 보정, YOLO/ByteTrack, 저장 | 53.78초 | 297.7 / 420.0 MiB |
| GeoCalib 핀홀, 방사 모델, 크롭·가로 압축 진단 | 47.70초 | 650.3 / 774.0 MiB |
| Perspective Fields | 8.39초 | 533.4 / 638.0 MiB |
| A–F 평가·합성 검증·포인트 클라우드와 탑뷰 저장 | 약 2.7초 | CPU |

RTX 5060 Ti, CUDA 12.8, Windows, Python 3.12, PyTorch 2.11.0+cu128, OpenCV 5.0.0, Ultralytics 8.4.191. GPU 메모리는 단계별 프로세스의 PyTorch 값이다. 영상 인코딩·라이브 지연이나 Jetson 성능은 위 표에서 제외했다. 수치·PNG·PLY·H.264 출력을 확인하고 Chromium으로 실험·검증 모드와 카메라 전환을 검사했다.

## 재현

저장소 루트에서 실행한다. 아래는 기존 CUDA 연구 환경을 재사용한 Windows 예시다. GeoCalib 코드 `1dedb29f94fc11b896c5f572005978aeebccd67f`는 Apache-2.0, 공식 v1.0 가중치는 CC BY 4.0이다. Perspective Fields 체크아웃 `d54be737d6eacfb9d39a2b7079a494924b45bb6c`의 360Cities/EDINA 비중심 모델을 사용했다. 배포 전에는 각 저장소 및 가중치의 사용 조건을 확인한다. [GeoCalib 코드·모델](https://github.com/cvg/GeoCalib) · [Perspective Fields 프로젝트](https://jinlinyi.github.io/PerspectiveFields/) · [공식 모델 사용법](https://github.com/jinlinyi/PerspectiveFields#model-zoo) · [YOLOv8 모델](https://docs.ultralytics.com/models/yolov8/)

```powershell
$py = 'C:\PRIVATE\venv\Scripts\python.exe'
$video = 'D:\PRIVATE\IMG_8568.MOV'
$weights = 'D:\PRIVATE\yolov8n-seg.pt'
$r77 = Join-Path $env:LOCALAPPDATA 'ParkingRealityView77'
$r78 = Join-Path $env:LOCALAPPDATA 'ParkingRealityView78'
$r = Join-Path $env:LOCALAPPDATA 'ParkingRealityView79-reproduce'
$env:TORCH_HOME = "$r/torch-cache"
$env:YOLO_CONFIG_DIR = "$r/yolo-config"
$cache = "$env:TORCH_HOME/hub/checkpoints"
New-Item -ItemType Directory -Force "$r/models", $cache | Out-Null
git clone https://github.com/cvg/GeoCalib "$r/GeoCalib"
git -C "$r/GeoCalib" checkout 1dedb29f94fc11b896c5f572005978aeebccd67f
git clone https://github.com/jinlinyi/PerspectiveFields "$r/PerspectiveFields"
git -C "$r/PerspectiveFields" checkout d54be737d6eacfb9d39a2b7079a494924b45bb6c
& $py -m pip install --target "$r/extra" --no-deps kornia==0.8.2 kornia-rs==0.1.10 lap==0.5.13
& $py -m pip install --target "$r/extra" --no-deps timm yacs omegaconf antlr4-python3-runtime==4.9.3 pyequilib==0.3.0 imageio scikit-learn joblib threadpoolctl cloudpickle narwhals
foreach($model in 'pinhole','distorted'){
    $file = "geocalib-$model.tar"
    curl.exe -fLsS --output "$r/models/$file" "https://github.com/cvg/GeoCalib/releases/download/v1.0/$file"
}
$pf = 'paramnet_360cities_edina_rpfpp.pth'
curl.exe -fLsS --output "$cache/$pf" "https://huggingface.co/spaces/jinlinyi/PerspectiveFields/resolve/main/models/$pf"
$env:PYTHONPATH = "$PWD/parking_reality_view;$r77/venv/Lib/site-packages;$r/GeoCalib;$r/PerspectiveFields;$r/extra"

& $py -B parking_reality_view/study79/track.py $video "$r77/study77-original/metrics.json" $weights "$r/tracks"
& $py -B parking_reality_view/study79/calibrate.py "$r/tracks" "$r/models" "$r/calibration"
& $py -B parking_reality_view/study79/compare_perspective.py "$r/tracks" "$r/calibration" "$cache/$pf" "$r/calibration-both"
& $py -B parking_reality_view/study79/assess.py "$r/tracks" "$r/calibration-both" $r78 "$r/analysis"
& $py -B parking_reality_view/study79/playback.py "$r/tracks" "$r/analysis" "$r/viewer"
& $py -B parking_reality_view/study79/test_validation.py
```

`track.py --decoder cpu`를 사용하면 다른 픽셀 형식이나 CUDA 디코더가 없는 환경에서 CPU로 읽는다. 해당 FFmpeg 버전에 따라 YUV 변환이 달라질 수 있다. `--device cpu`는 모델의 CPU 추론 옵션이며 위 성능 수치와 직접 비교하지 않는다. 실행마다 새 결과 폴더를 지정한다. 연구 78의 로컬 추론 결과와 모델 가상 환경이 선행 조건이다.

- `calibration-both/calibration.json` — 시점별 GeoCalib·Perspective Fields 내부 파라미터와 불확실성.
- `analysis/metrics.json`, `analysis/synthetic/` — A–F 결과, 공통 관측 분모, 합성 정답 및 복원 비교.
- `analysis/<tile>/<window>/` — 캘리브레이션과 수평선·중력, 궤적 및 소실 후보, 구조물 선분, 시각화와 개별 실험 수치.
- `viewer/viewer.html` 및 `viewer/<tile>/` — 오프라인 3D 뷰어, 패널별 2fps CCTV, 탑뷰, PLY, 가설 비교 PNG, 동시 재생 H.264 MP4.

## 연구 80으로 넘기는 조건

우선 재촬영 전 CCTV 녹화 파일을 확보하면 모니터 원근·표시 크롭·카메라 렌즈의 영향을 분리할 수 있다. 단일 촬영에서 서로 다른 두 방향으로 충분히 이동하는 차량과 경계에 잘리지 않은 접지 관측, 또는 서로 떨어진 여러 기둥의 연속 수직선이 필요하다. 경사로와 평탄 통로가 한 장면에 섞이면 평면별 증거가 필요하다. 이번 설치에서 가장 단서가 많은 좌상은 이동 궤적, 좌하는 깊이 법선의 후속 연구 대상이다. 세 카메라 모두 공간 승격을 보류했다. 같은 영상의 이미지 반복 실험과 독립 장소 또는 물리 좌표 검증은 별도로 기록한다.
