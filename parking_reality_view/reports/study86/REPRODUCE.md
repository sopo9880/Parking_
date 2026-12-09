# 연구 86 재현 방법

연구 85 게시 커밋 `d65aee1`과 사전 기준 `d37717c`를 사용한다. 아래 실행의 현장 자료는 저장소 밖에 둔다. 이전 로컬 결과 `R81`~`R85`, Windows CUDA Python 환경, FFmpeg와 Chrome, 동결 원본 및 가중치, 모니터 ROI 자동 분리 JSON, R76 동결 기록과 원본 코드 체크아웃이 필요하다. 평가용 역사 CSV와 기존 R55 정답은 마지막 감사 단계에서만 읽는다.

```powershell
$Base = "$PWD/parking_reality_view"
$env:PYTHONPATH = (@($Base) + (79..86 | ForEach-Object { "$Base/study$_" })) -join ';'
$Code = "$Base/study86"
$Report = "$Out/shareable"
New-Item -ItemType Directory -Force $Out,$Report | Out-Null
& $Py "$Code/batch86.py" $Original $Monitor $YoloV8m $R82 "$Out/batch"
& $Py "$Code/pace86.py" $Original $Monitor $YoloV8m "$Out/pace.json"
& $Py "$Base/study82/legacy82.py" $LegacyRepo $Freeze "$Out/legacy-replay" --historical-exact-rois
& $Py "$Code/replay86.py" $R81 $R83 $R84 "$Out/event-replay"
& $Py "$Code/stress86.py" "$Out/synthetic-event.json"
& $Py "$Base/study84/stress84.py" $R84 $R82 $R83 "$Out/regression"
& $Py "$Code/native86.py" $Original $Monitor $R85 "$Out/native"
& $Py "$Code/classifier86.py" $Freeze $R83 $R84 "$Out/event-replay" "$Out/classifier-transfer.json"
& $Py "$Code/deliver86.py" $Out $R83 $R84 $R85 "$R82/legacy-native-final" "$Base/reports/study85" $Report
& $Py "$Base/study85/browser85.py" $Chrome $Out $Report
& $Py "$Code/verify86.py" $Out $Report $Chrome
& $Py "$Code/common86.py" "$R82/legacy-native-final" $Monitor $R81 $R84 "$Out/event-replay" "$Out/common-scope.json"
& $Py "$Code/audit86.py" $Out $HistoryCsv $R81 $R55Gold "$R82/legacy-native-final" $Report
& $Py "$Code/figure86.py" "$Report/metrics.json" "$Report/performance-comparison.png"
```

- 시각별 변형 배치 로그와 모델 출력은 로컬에 남긴다. `classic` 레거시 비교는 기존 설정을 사용한다. 체크포인트 시각까지의 미래 없는 자동 후보 구성은 운영 좌표가 필요 없다.
- `YOLOv8m.pt` 해시, 허용 차종, 이미지 크기 및 정밀도는 `protocol.json`에 있다. 연구 85의 OSNet 원본 ONNX와 해시는 연구 85 결과를 사용한다. PyTorch, CUDA, OpenCV, ONNX Runtime, NetworkX, SciPy, scikit-learn, matplotlib, websocket-client가 필요하다.
- 로컬 `viewer/index.html`은 원본과 기능 지도 비교, `viewer/blind-review.html`은 독립 평가 도구다. 결과 JSON을 별도 평가 폴더에 보관한다. `viewer/synchronized-local.mp4`와 원본은 GitHub에 게시하지 않는다.
- 공유 HTML은 20초 실제 실행 사례를 원본 없이 보여 준다. 3D와 공개 MP4는 카메라별 정규화 영상 좌표를 사용하고, 보관 또는 확정 표시는 현재 추론 근거를 따로 나타낸다.
