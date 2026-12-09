# 입출차 판단 연구 재현

번외 연구 3 `cbebfa3`에서 분기했다. 실험 조건은 `8879807`의 `protocol.json`에 기록했다. 원본 1920×1080 현장 영상, 연구 77 자동 분리 좌표 JSON, 동결 YOLOv8n-seg, 연구 82·83·84·86 및 번외 1·3의 로컬 결과가 필요하다. 프로그램은 Python CUDA, Ultralytics, OpenCV, SciPy, matplotlib, psutil, FFmpeg, Chrome, websocket-client를 사용한다.

```powershell
$Base = "$PWD/parking_reality_view"
$Code = "$Base/study-event-evidence"
$env:PYTHONPATH = (@($Base,"$Base/study-delta","$Base/study-relative") + (79..86 | ForEach-Object { "$Base/study$_" })) -join ';'
New-Item -ItemType Directory -Force $Out,$Report | Out-Null
& $Py "$Code/record.py" $OriginalVideo $MonitorJson $YoloV8nSeg $ObservabilityRoot $DeltaRoot "$Out/native"
& $Py "$Code/synthetic.py" "$Out/synthetic.json"
& $Py "$Base/study84/stress84.py" $R84 $R82 $R83 "$Out/regression"
& $Py "$Code/replay.py" "$Out/native" $R86 $DeltaRoot "$Out/replay"
& $Py "$Code/evaluate.py" $Out $R86 $ObservabilityRoot $HistoryCsv "$Report/metrics.json"
& $Py "$Code/deliver.py" $Out $R83 $Report
& $Py "$Code/browser.py" $Out $Report $Chrome
```

- 사건 추론·선정 명령에는 사람 정답의 경로를 넘기지 않는다. `evaluate.py`가 봉인 SHA-256을 확인한 뒤 역사 수량을 읽는다.
- 로컬 `viewer/index.html`에서 행동 추론 근거를 선택하고 `viewer/native-evidence.html`에서 원본 고속 검출 단서를 확인한다. 두 화면은 AI 추론을 열어 두는 연구 화면이다.
- `viewer/blind.html`은 사례 이름과 로컬 탐색 위치만 받는다. 판단은 평가용 JSON을 다운로드해 기록한다. 실제 라벨이 들어오기 전 현장 정답 필드는 미검증이다.
- 공유 보고서와 MP4에는 CCTV 영상이나 사례별 외형·시간·박스가 들어가지 않는다.
