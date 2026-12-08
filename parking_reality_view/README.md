# Parking Reality View 연구 77

## 목적과 결과

커넥트 현대 CCTV 모니터 재촬영 원본에서 영상만으로 복원할 수 있는 범위를 확인했다. 2026-12-08에 1,230.792초, 1920×1080 원본 전 구간을 균등 표본화했다. 추론은 영상과 공개 사전학습 모델만 읽었다. 주차면 좌표, 차량 정답, 사람이 지정한 기준점과 기존 운영 설정을 입력하지 않았다. 운영 ROI는 완성된 출력의 경계를 비교하는 별도 평가에서만 열었다.

**자동 분리가 가능했던 범위**는 모니터 패널의 원근 보정, 카메라별 반복 선분, 세 카메라의 상대 깊이 지도다. 주차면, 기둥, 벽체, 바닥과 램프의 공간 좌표, 거리 척도, 카메라 연결 및 사각지대는 `UNKNOWN`이다. 확인된 주차면 수는 `null`로 기록했다. 결과 좌표는 패널별 보정 픽셀이며 깊이는 모델별 상대값이다.

## 저장소와 개발 환경 감사

| 항목 | 확인 결과 |
| --- | --- |
| GitHub | [sopo9880/Parking_](https://github.com/sopo9880/Parking_) 공개 저장소. `origin/main`은 운영 릴리스 `e095048` (`v16.5.7`). 새 연구는 해당 커밋에서 독립 분기한 `research/parking-reality-view-77`에 있다. |
| 동결 비교 기준 | 같은 원격 주소를 가진 별도 로컬 연구 체크아웃에서 연구 75 `b7f5873b63f6fc43d5e3aff56b0d7a5fb6209a32`, 연구 76 `405af26593a905b0bb75a3f49391750ef5a4cfc3`을 확인했다. 75→76 커밋 차이는 독립 현장 등록·동결·감사·평가 코드와 문서 및 테스트 추가다. |
| 기존 처리 | `rois.json`의 운영자 지정 사각형을 `utils.py`에서 보정해 3개 CCTV를 추출한다. `detector.py`는 YOLO 검출 후 타일·클래스 중복 억제를 적용한다. `slot_engine.py`는 카메라 내 중심거리·IoU 추적, Local 관측과 Global 슬롯 연결, 시간 근거 기반 점유를 처리한다. 연구 75는 가림 중 소유 연속성과 점유 확정을 분리한다. |
| 기존 32 Local | 운영 승인 범위는 8 Local이다. 나머지 24 Local과 미검증 교차 CCTV 11개는 연구 76 보고서에 별도로 기록돼 있다. 기존 Local은 카메라별 관측 단위다. 실제 주차장 물리 면 총수는 별도 검증 대상이다. |
| 비교 평가 자산 | 연구 76의 `r76_field.py`와 `r76_metrics.py`는 사전 등록, 분리 추론, 봉인, 정답 후평가에 재사용할 후속 인터페이스다. 연구 76의 외부 검증 실행은 `TEST_ONLY`로 기록돼 있다. 이번 단계에서 차량 수나 점유 정확도를 새로 채점하지 않았다. |
| 실험 PC | Windows, Intel Core Ultra 7 265F 20코어, RAM 약 32 GiB. RTX 5060 Ti 16,311 MiB, 드라이버 621.40. `nvidia-smi`의 CUDA 표시 13.5는 드라이버 보고값이다. |
| 파이썬·CUDA | Python 3.12.10 기본 환경은 PyTorch 2.12.0+cpu, OpenCV 4.13.0, NumPy 2.4.6. 기존 연구 가상 환경에서 PyTorch 2.11.0+cu128의 CUDA 12.8 장치 접근과 실제 추론을 확인했다. 깊이 실험은 해당 가상 환경의 OpenCV 5.0.0을 사용했다. |
| Jetson | 기존 연구의 `r61_jetson.py`, `r67_environment.py`, `r67_jetson.sh`를 확인했다. 이 세션의 Windows 환경에서 실제 Jetson 장비의 JetPack, TensorRT, 처리 지연, 전력을 측정하지 않았다. 앞으로 연구 PC에서 공간 초기화 후 Jetson은 좌표 읽기, 차량 검출·추적·상태 갱신을 담당한다. |

신규 코드는 기존 엔진을 import하지 않는다. 기존 ROI 처리에는 수동 좌표가 포함되므로 가설 검증 파이프라인을 분리했다. 평가 자료는 명령을 별도로 실행해야 읽힌다. 운영 브랜치와 로컬 동결 브랜치는 그대로 두었으며 영상, 좌표, 프레임, 시연, 가중치는 이 커밋에 포함하지 않았다.

## 실험 방법과 측정 결과

1. 2×2 모니터 배치라는 구조 가정하에 LSD로 화면의 수평·수직 선을 찾고 외곽 사각형과 내부 이음선이 하나의 원근 격자로 설명되는 후보를 선택했다. 첫 시도는 서로 다른 툴바·모니터 외곽을 골랐다. 13개 표본의 시간 분할에서 최대 27.59px 차이로 실패했다. 공통 원근 조건을 적용한 뒤에도 합성 화면에서 선을 찾으면 최대 31.74px 차이가 났다. 최종 방식은 원본 프레임마다 경계를 찾은 후 중앙값을 취한다. 좌표는 사람이 정하지 않았으며 다른 모니터 레이아웃으로의 일반화는 미검증이다.
2. 패널별로 호모그래피를 적용한 뒤 동영상 표본의 중앙값 합성과 시간 변화량을 계산했다. 오래 정차한 차량, 반사, 모아레, 천장 및 차체 윤곽도 남는다. 정적 합성의 픽셀은 여러 시각을 합친 값이며 특정 시각의 직접 관측과 같은 의미를 갖지 않는다. 렌즈 방사 왜곡이나 CCTV 렌즈 자체의 캘리브레이션은 적용하지 않았다.
3. LSD와 Canny+확률적 Hough의 선분을 시간 분할 양쪽에서 찾았다. 색상과 위치 관계를 확인하기 전까지 이 선들은 미분류 영상 윤곽이다. SIFT 양방향 최근접 대응에 충분한 표본이 있으면 RANSAC으로 투영을 시험하고 홀드아웃 재투영 오차와 공간 분포를 진단한다. 원본에서는 세 쌍 모두 후보 부족으로 호모그래피 단계에 도달하지 않았다. 시간에 따른 같은 CCTV 영상은 다중 시점으로 쓰지 않았다.

| 테스트 | 결과 |
| --- | --- |
| 개발 원본, 61프레임 | 61개 모두 경계 후보 검출, 변동이 큰 1개 제외 후 60개 사용. 3개 활성 CCTV, 우측 상단 미사용 패널 `UNKNOWN`. |
| 교대 표본 간 9개 격자 교점 | 중앙값 0.160px, 최대 0.553px 차이. 960×540 처리 화면 기준 반복성. |
| 사후 ROI 폴리곤 IoU | 좌상 CCTV1 97.13%, 좌하 CCTV2 95.57%, 우하 CCTV3 97.92%. 사람 운영 ROI와 패널 경계 비교이며 물리 공간 오차는 측정할 수 없다. |
| 같은 촬영 H.264 SDR 변환본, 31프레임 | 31개 사용, 활성 3개 및 우상 `UNKNOWN` 재현. 최대 교점 차이 0.715px. 독립 현장 시험으로 집계하지 않았다. |
| 균일 회색 영상, 12프레임 | 유효 격자 0개. `UNKNOWN`. |
| 반복 선분 수/후보 수, 좌상·좌하·우하 | LSD 13/61, 12/45, 23/46. Hough 29/142, 28/191, 27/181. 특히 좌하 Hough는 바닥 얼룩과 반사에서도 반복 선분을 생성했다. |
| CCTV1↔2, 1↔3, 2↔3 | SIFT 상호 일치 0, 2, 0개. 전역 좌표와 중첩 여부는 `UNKNOWN`. |
| 공간 분석 선행 단계 | 표본 읽기 6.45초, 모니터 격자 3.24초, 구조 단서·특징점 1.75초. 총 11.44초. |

### 단안 상대 깊이 모델 비교

| 모델 / 장치 | 초기화 / 준비 추론 | 패널당 지연 p50 / p95 / p99 | VRAM |
| --- | --- | --- | --- |
| Depth Anything V2 Small, CPU | 3.60초 / 0.29초 | 192.1 / 197.0 / 197.3ms | 해당 없음 |
| Depth Anything V2 Small, RTX 5060 Ti | 5.14초 / 2.67초 | 22.2 / 23.3 / 23.4ms | PyTorch 최대 할당 202.4 MiB, 최대 예약 272 MiB |
| DA3-SMALL 깊이 전용 ONNX, CPU | 1.11초 / 0.42초 | 385.2 / 410.2 / 411.0ms | 해당 없음 |

두 실행은 같은 480×270 패널 합성 3개와 시간 분할 합성 6개를 사용했다. 표의 지연은 모델별 준비 추론 1회를 제외한 9회 표본에서 RGB 입력 처리, 추론, CPU 반환과 크기 복원을 포함한다. DA3 ONNX는 518×518 RGB 입력으로 변환했다. ONNX CUDA 경로는 시험하지 않았다. 배경·라인 단계와 깊이 CPU 단계는 별도 프로세스에서 각각 11.44초, 11.02초 걸렸다. 지연 분위수는 탐색용이며 실시간 시스템 처리량으로 환산하지 않았다.

- 좌상·좌하·우하에서 모델 간 순위 상관은 0.980, 0.800, 0.836이었다. 각 모델 내 시간 분할 합성 간 상관은 0.998 이상이었다. 같은 카메라에서 얻은 유사한 합성 간 일치도이므로 상대 거리 정확도로 해석할 수 없다.
- 미리보기 면적은 패널별 75.1%, 62.6%, 72.7%였다. 시간 변화와 패널 경계 때문에 마스크된 영역은 회색 `UNKNOWN`으로 렌더링했다. 색으로 표시된 픽셀에도 모델 불확실성이 있으며 그림에서 패널별 색 범위를 별도로 정규화했다.
- V2 Small을 다음 단일 CCTV 실험의 속도 기준으로 사용하고, DA3-SMALL은 모델 간 불일치 진단에 사용한다. 하단 카메라에서는 차체와 기둥, 천장 및 반사 부근 상대 깊이 순서가 두 모델에서 달랐다. 실제 공간의 거리·높이나 주차면 개수는 이 출력에서 확정할 수 없다.

## 기술 선택

| 후보 | 연구 77 판단 |
| --- | --- |
| OpenCV, 호모그래피, SIFT, RANSAC | 화면 분리와 선분·정합 근거 진단에 직접 실행했다. 패널 펴기는 모니터 평면 변환이다. 실제 바닥 투영에는 별도의 바닥 증거와 검증이 필요하다. [OpenCV Hough](https://docs.opencv.org/4.x/d9/db0/tutorial_hough_lines.html) · [단일 시점 계측](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/criminisi_dagm2002.pdf) |
| Depth Anything V2 Small / V3 Small | V2 Small 가중치와 DA3-SMALL 원본 가중치 Apache-2.0. V2는 HF 공식 변환, DA3는 서드파티 깊이 전용 ONNX 변환으로 실제 실행했다. DA3 원본의 자세·신뢰도 출력과 수치 동등성은 시험하지 않았다. [V2 모델 안내](https://github.com/DepthAnything/Depth-Anything-V2#license) · [V3 모델 카드](https://huggingface.co/depth-anything/DA3-SMALL) · [ONNX 변환 설명](https://huggingface.co/zerochocobo/DepthAnything3_ONNX) |
| SAM 2.1 / YOLO | SAM 2.1의 분할과 기존 YOLO 검출을 차량·가림 마스크 비교 후보로 남겼다. 범용 마스크는 바닥 클래스의 정답을 제공하지 않는다. SAM 2 체크포인트 Apache-2.0. Ultralytics 코드는 AGPL-3.0이며 운영 배포 조건은 사용 모델과 라이선스를 별도로 확인한다. 이 단계에서 새 검출 실행은 하지 않았다. [SAM 2](https://github.com/facebookresearch/sam2) · [Ultralytics](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) |
| VGGT / DUSt3R / MASt3R / DA3 다중 뷰 | 실제 중첩이 검증된 CCTV에서 카메라 자세와 공간 대응 후보를 비교할 수 있다. 현재 SIFT 대응과 중첩 확인이 부족해 시간 프레임을 시점으로 쌓지 않았다. VGGT 상업용 체크포인트와 최초 가중치 조건이 다르며 DUSt3R·MASt3R은 CC BY-NC-SA 4.0 및 학습 데이터·기초 가중치 조건을 검토해야 한다. 실행하지 않았다. [VGGT](https://github.com/facebookresearch/vggt) · [DUSt3R](https://github.com/naver/dust3r) · [MASt3R](https://github.com/naver/mast3r) · [DA3](https://github.com/ByteDance-Seed/Depth-Anything-3) |
| 소실점, 자동 캘리브레이션, 바닥 평면 RANSAC, BEV | 가림을 배제한 바닥 선분 두 방향과 프레임 분할 간 안정성이 확보될 때만 카메라 로컬 평면과 상대 BEV를 승인할 후보. 미터 척도에는 별도 기준이 필요하다. 연구 77에서는 바닥 평면·BEV를 생성하지 않았다. |
| 3DGS / NeRF / Open3D / Three.js | 3DGS·NeRF는 검증된 여러 시점과 카메라 자세를 확보한 후 렌더링 비교 대상으로 둔다. Open3D 및 Three.js는 측정·표시 후보로 남겼다. 실행하지 않았다. [3DGS](https://github.com/graphdeco-inria/gaussian-splatting) · [Nerfstudio](https://github.com/nerfstudio-project/nerfstudio) · [Open3D](https://github.com/isl-org/Open3D) · [Three.js](https://github.com/mrdoob/three.js) |

## 재현

PowerShell에서 저장소 루트로 이동한다. OpenCV 단계에는 NumPy와 OpenCV만 필요하며 후평가와 깊이 비교에는 SciPy를 사용한다. 깊이 모델은 파일 다운로드 단계에서만 Hugging Face에 연결한다. 추론 코드는 캐시만 읽으며 CCTV를 네트워크로 보내는 코드가 없다.

```powershell
$work = Join-Path $env:LOCALAPPDATA 'ParkingRealityView77'
python -m venv "$work/venv"
$py = "$work/venv/Scripts/python.exe"
& $py -m pip install -r parking_reality_view/requirements.txt
& $py -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu

$video = 'D:\PRIVATE\IMG_8568.MOV'
$out = Join-Path $work 'reproduce-geometry'
& $py parking_reality_view/reconstruct.py $video $out --samples 61

& $py -c "from huggingface_hub import snapshot_download; snapshot_download('depth-anything/Depth-Anything-V2-Small-hf', revision='5426e4f0f36572d16453bbda7a8389317b1bef99', allow_patterns=['config.json','preprocessor_config.json','model.safetensors'])"
& $py -c "from huggingface_hub import hf_hub_download; hf_hub_download('zerochocobo/DepthAnything3_ONNX','da3_small.onnx',revision='1b9497b3fe0ef102692dbcaa5e0ce5639c861b41')"
& $py parking_reality_view/depth_compare.py $out (Join-Path $work 'reproduce-depth-cpu')
& $py parking_reality_view/render_preview.py $video "$out/metrics.json" "$out/rectification-demo.mp4" --start 35 --seconds 20
```

CUDA 비교는 PyTorch와 torchvision의 `cu128` 빌드가 설치된 별도 환경에서 깊이 명령에 `--v2-device cuda`를 넣는다. 이 옵션에서도 DA3는 CPU에서 실행된다. 새 출력 폴더 이름을 사용한다. 후평가를 실행할 때만 기존 운영자 ROI 파일을 지정한다.

```powershell
$legacyRoIs = 'D:\PRIVATE\rois.json'
& $py parking_reality_view/evaluate_monitor.py "$out/metrics.json" $legacyRoIs --reference-size 1920 1080
```

| 로컬 산출물 | 내용 |
| --- | --- |
| `study77-original/metrics.json` | 표본 시각, 패널 분리 근거, 선분 결과, CCTV 쌍 진단, 구축 시간 |
| `study77-original/legacy-roi-evaluation.json` | 추론 이후 추정·참조 파일 해시와 운영 ROI IoU |
| `study77-original/monitor-grid.png`, `rectification-demo.mp4` | 실제 원본 화면과 자동 보정 경계, 20초 원본·보정 CCTV 동시 재생 |
| `study77-original/<tile>/` | 합성 영상, 시간 분할 합성, 시간 안정성 마스크, LSD/Hough 비교 |
| `study77-depth-cpu/`, `study77-depth-cuda/` | 단계별 소요 시간, PNG 비교, 모델별 상대 깊이 원본 배열 및 마스크 NPZ |
| `study77-transcode/`, `study77-negative/` | 동일 촬영 재인코딩과 균일 회색 대조군 |

NPZ에는 카메라 픽셀과 정렬된 모델별 원시 상대 깊이, 합성 안정성 마스크와 미리보기 마스크가 있다. V2는 값이 클수록 가깝고 DA3는 값이 작을수록 가깝다. 서로 다른 패널 및 체크포인트 사이의 스케일은 연결하지 않는다.

## 연구 78의 검증 기준

카메라 한 대에서 시간 변화, 차량 가림과 반사를 분리해 바닥 후보를 먼저 얻는다. 소실점으로 상대 바닥 투영을 계산하기 전에 서로 다른 방향의 반복 선분과 떨어진 시간 구간의 재현성을 검사한다. 바닥 바깥과 가려진 영역은 `UNKNOWN`으로 유지한다. 자동 후보를 봉인한 후 검수자가 지정한 바닥·주차선 또는 기존 32 Local 참조와 평가 단계에서만 비교한다. 합성 영상의 보기 좋은 정도와 공간 오차를 따로 기록한다.

물리 구조 일반화에는 승인된 미사용 현장 세션을 설치·촬영 단위로 사전 등록한다. 알려진 길이 또는 별도 측량을 확보했을 때만 미터 오차를 낸다. 공개 CNRPark+EXT와 PKLot은 점유·주차면 검증에 사용하고, 연구 76에서 이미 사용한 표본은 반복 비교로 기록한다. 동일한 시각·지표·물리 집계 범위가 확보된 뒤에 동결 연구 75·76 엔진과 차량 수 MAE, RMSE, ID 변경, False EMPTY/OCCUPIED 및 UNKNOWN을 비교한다. [CNRPark+EXT](https://cnrpark.it/) · [PKLot](https://web.inf.ufpr.br/vri/databases/parking-lot-database/)
