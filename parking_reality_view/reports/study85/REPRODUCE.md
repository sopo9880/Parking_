# 연구 85 재현 방법

연구 기준 커밋은 3385b7b이고, 연결과 집계 사전 설정은 5c448c3의 `study85/protocol.json`에서 확인한다. 검증 시각은 모델 선택 및 임계값 조정에 사용하지 않는다. 연구 85는 연구 82 전체 검출, 연구 83 CCTV별 2 FPS 패널과 관측 로그, 연구 84 점진 지도와 E 집계를 입력으로 사용한다. [연구 82](../study82/README.md) · [연구 83](../study83/README.md) · [연구 84 재현](../study84/REPRODUCE.md)

## 입력

- 로컬 선행 결과 폴더 `R77`, `R81`, `R82`, `R83`, `R84`와 원본 영상 경로 `SourceVideo`
- 원본 사진 또는 영상과 별도로 보관한 역사 집계 CSV `HistoryCsv`. `score85.py`에서만 읽는다.
- YOLOv8m 검출 가중치 `YoloWeight`와 연구 77 모니터 분리 결과 JSON `Monitor`
- 로컬 모델 파일 `vehicle-osnet.onnx`와 `resnet50.pth`. SHA-256은 [지표 JSON](metrics.json)에서 대조한다. [OSNet 원본 ONNX](https://storage.openvinotoolkit.org/repositories/open_model_zoo/public/2022.1/vehicle-reid-0001/osnet_ain_x1_0_vehicle_reid.onnx) · [ResNet50 IMAGENET1K_V2](https://download.pytorch.org/models/resnet50-11ad3fa6.pth)
- KITTI Tracking 공개 서브셋. 제공자 데이터의 `data_tracking_label_2.zip`, `data_tracking_calib.zip`을 로컬의 `public/label.zip`, `public/calib.zip`으로 저장한다. 스테레오 패널 72개는 아래 범위 다운로드가 가져온다. [KITTI 다운로드](https://www.cvlibs.net/datasets/kitti/eval_tracking.php)
- Python 3.12 환경 및 FFmpeg, Chrome. 실측 버전은 지표 JSON에 있다. 선행 연구 의존성 외에 ONNX Runtime 1.24.4, NetworkX, SciPy, scikit-learn, websocket-client가 필요하다.

## 로컬 실행 순서

PowerShell에서 연구 브랜치 저장소 루트로 이동한다. `$Py`, `$Out`, `$R81`~`$R84`, `$SourceVideo`, `$YoloWeight`, `$Monitor`, `$HistoryCsv`, `$Chrome`을 위의 로컬 경로로 설정한다. `$Out`은 저장소 밖의 새 실행 폴더다. `$Out/weights`와 `$Out/public`은 위 입력을 넣어 준비한다. 각 도구는 단계별 출력과 처리 지표를 기록한다.

```powershell
$Base = "$PWD/parking_reality_view"
$env:PYTHONPATH = (@($Base) + (79..85 | ForEach-Object { "$Base/study$_" })) -join ';'
$Code = "$Base/study85"
$Export = "$Out/report-bundle"
& $Py "$Code/camera85.py" $SourceVideo $YoloWeight $Monitor $Out clock
& $Py "$Code/camera85.py" $SourceVideo $YoloWeight $Monitor $Out batch
& $Py "$Code/features85.py" "$Out/weights" $R83 "$Out/appearance"
& $Py "$Code/associate85.py" $R83 "$Out/appearance" "$Out/association-audited"
& $Py "$Code/score85.py" $HistoryCsv $R81 $R82 $Out
& $Py "$Base/study84/stress84.py" $R84 $R82 $R83 "$Out/regression"
& $Py "$Code/public_fetch85.py" "$Out/public"
& $Py "$Code/public_eval85.py" "$Out/public" "$Out/weights" "$Out/public-evaluation.json"
& $Py "$Code/deliver85.py" $Out $R83 $R84 "$Base/reports/study84" $Export
& $Py "$Code/browser85.py" $Chrome $Out $Export
& $Py "$Code/publish85.py" $Out $R82 $R84 $Export
```

## 검수와 게시

- 로컬 `viewer/index.html`에서 후보를 선택하면 세 원본 패널과 해당 시각의 공간이 표시된다. 슬라이더로 전후 구간을 재생해 일시 가림, 다른 차량 등장, 화면 이탈을 검수한다. 기존 36프레임 도구에도 접근할 수 있다. 판정 JSON을 내려받아 별도 평가 폴더에 보관한다.
- `viewer/cctv-and-3d-local.mp4`, 로컬 브라우저 화면, 외형 특징 배열, 대응 후보 로그, 원본 자료와 검수 JSON은 게시 대상에서 제외한다.
- 공유 폴더의 HTML을 직접 실행해 CCTV 영상 요소가 0개인지 확인한다. 공개 MP4는 실제 시각화만 포함하며 오디오 트랙이 없다. OBJ에는 텍스처 링크가 없고 메시에 연구 번호와 생성 근거가 기록된다.
- 산출물 검수 뒤 연구 번호별 GitHub 경로에 보고서와 공유 파일을 게시하고 [전체 인덱스](../README.md)를 갱신한다.
