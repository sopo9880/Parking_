# 번외 연구 3 재현 방법

기준은 번외 연구 2 `1fa975f`, 사전 설정은 `c2a246c`다. Windows CUDA Python, OpenCV, PyTorch와 Ultralytics, SciPy, matplotlib, psutil, FFmpeg/FFprobe, Chrome 및 websocket-client를 준비한다. 로컬 원본, 연구 77 모니터 보정 JSON, 동결 YOLOv8n-seg, 연구 82·83 결과와 번외 연구 1 후보 로그가 필요하다. 모든 로컬 검수 자료는 저장소 밖의 `$Out`에 남긴다.

```powershell
$Base = "$PWD/parking_reality_view"
$Code = "$Base/study-observability"
$env:PYTHONPATH = (@($Base,"$Base/study-delta","$Base/study-relative") + (79..86 | ForEach-Object { "$Base/study$_" })) -join ';'
New-Item -ItemType Directory -Force $Out,$Report | Out-Null
& $Py "$Code/motion.py" $OriginalVideo $MonitorJson "$Out/motion"
& $Py "$Code/masks.py" $OriginalVideo $MonitorJson $YoloV8nSeg "$Out/masks"
& $Py "$Code/adaptive.py" $Out $OriginalVideo $MonitorJson $YoloV8nSeg "$Out/adaptive"
& $Py "$Code/seal.py" 18 $Out
& $Py "$Code/score.py" $Out $HistoryCsv $R82 "$Report/metrics.json"
& $Py "$Code/deliver.py" $Out $R83 $DeltaRoot $Report
& $Py "$Code/browser.py" $Out $Report $Chrome
```

- `seal.py`에는 역사 파일 인자가 없다. `score.py`는 먼저 봉인 SHA-256을 확인하고 나서 역사 정답을 읽는다. `adaptive.py`는 영상 움직임 신호로만 구간을 선택한다.
- `blind/index.html`에서 세 원본 패널이 같은 모니터 시각으로 재생되며, 37개 사례에 대한 판정을 평가용 JSON으로 내보낼 수 있다. 화면에 필요한 정보는 사례 ID와 모니터 시각뿐이다. `blind-review-key-local.json`은 검수가 끝날 때까지 검수 화면과 분리한다.
- 공개 HTML과 브라우저 시연에는 원본 CCTV, 사례의 촬영 시각, 차량 박스나 개별 식별자가 포함되지 않는다.
