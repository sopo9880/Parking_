# 재현 방법

저장소 루트에서 실행한다. Python에 OpenCV, NumPy, SciPy, Matplotlib, PyTorch 및 Ultralytics를 설치한다. 실측 환경은 PyTorch 2.11.0+cu128, Ultralytics 8.4.191, RTX 5060 Ti다. FFmpeg는 CUDA 디코드 및 H.264 인코드를 지원해야 한다. 원본, 중간 패널, 검수 자료와 상세 출력은 공개 경로 바깥에서 처리한다.

PowerShell 변수에 승인된 로컬 경로를 지정한다. `$monitor`는 연구 77 자동 모니터 분리의 결과 JSON, `$weights`는 해시가 고정된 YOLOv8m 가중치다. `$out`은 저장소 외부 작업 디렉터리다. `$ranges`는 Work가 픽셀 변화로 선정한 `[카메라, 시작 초, 종료 초, 반초 격자 간격]` 목록이다. 관찰 과정에서 생성한 `work-stage.json`과 범위 목록은 로컬 보관 산출물이다. `work-stage.json`은 원래 관찰 판정을 재실행 대신 재사용하며 평가기가 해시를 검사한다.

```powershell
$src = "parking_reality_view/study-moving-count"
$pub = "parking_reality_view/reports/parking-moving-count"
python "$src/survey.py" "$video" "$monitor" "$out"
python "$src/review.py" "$out" "$ranges"
python "$src/engine.py" "$out" "$weights" "$out/automatic-stage.json"
python "$src/engine.py" "$out" "$weights" "$out/flow-stage.json" --flow-guard
Get-FileHash "$out/work-stage.json", "$out/automatic-stage.json", "$out/flow-stage.json" -Algorithm SHA256
python "$src/evaluate.py" "$out/work-stage.json" "$out/automatic-stage.json" "$out/pixel-audit.json" "$history" "parking_reality_view/reports/parking-partial-count/metrics.json" "$out" "$pub" --seed 18 --flow "$out/flow-stage.json"
python "$src/media.py" "$out" "$pub"
```

직접 관찰 자료는 역사 수량과 검출 로그를 열기 전에 기록했다. `$history`는 00:00–20:30의 10초 간격 124행 역사 CSV다. 두 추론 명령에는 이를 전달하지 않는다. 런타임이 포함된 자동 실행 파일의 해시는 재실행마다 달라질 수 있다.

`$out/moving-tracker-local.mp4`와 `$out/viewer-run-local.png`에는 실제 CCTV 및 추적 라벨이 담겼다. `$out/scoring-local.json`은 시각별 평가와 Work 관찰 대응 후보를 기록한다. 이번 공개 영상은 실제 평가 시계열을 요약 재생한 결과다.
