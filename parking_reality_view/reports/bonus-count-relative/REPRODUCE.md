# 번외 연구 2 재현 방법

번외 연구 1 `cc356a6`에서 분기했다. 사전 기준은 `19b8c67`이고 모든 현장 출력은 저장소 밖의 `$Out`에 기록한다. R82 전체 동결 검출, R83 보정 CCTV, R86 사후 사건 진단, 번외 연구 1의 수량·경계 후보 로그가 필요하다. Python 환경에 NumPy, OpenCV, PyTorch CUDA, matplotlib, psutil, websocket-client, FFmpeg/FFprobe 및 Chrome을 준비한다.

```powershell
$Base = "$PWD/parking_reality_view"
$Code = "$Base/study-relative"
$env:PYTHONPATH = (@($Base,"$Base/study-delta") + (79..86 | ForEach-Object { "$Base/study$_" })) -join ';'
New-Item -ItemType Directory -Force $Out,$Report | Out-Null
$Initial = [int]((Get-Content $HistoryCsv -TotalCount 2 | ConvertFrom-Csv).ground_truth_unique_vehicle_count)
& $Py "$Code/relative.py" $Initial $R82 $R83 $DeltaRoot "$Out/field"
& $Py "$Code/fast.py" $OriginalVideo $MonitorJson $YoloV8m "$Out/field/probe-windows.json" "$Out/native"
& $Py "$Code/review.py" $Out $HistoryCsv "$Report/metrics.json"
& $Py "$Code/post_video.py" $Out $R86 "$Report/metrics.json"
& $Py "$Code/deliver.py" $Out $R83 $DeltaRoot $Report
& $Py "$Code/browser.py" $Out $Report $Chrome
```

- 최초 행에서 얻은 정수 외에 `relative.py`에는 역사 정답 파일 경로가 없다. `review.py`가 예측 SHA-256을 검증한 후 정답을 읽는다. `fast.py`의 시험 구간은 미주석 관측 진폭과 픽셀 변화만으로 정한다.
- `viewer/index.html`에서 역사 변화 14건의 시각으로 이동할 수 있다. 원본 세 패널이 같은 모니터 시각을 사용한다. 기존 화면 경계 9개는 별도 로컬 검수 링크에서 본다.
- `review-ui.html`은 공개 집계 화면이다. 원본 영상, 개별 차량 좌표·장기 ID, 검수 클립은 게시하지 않는다.
