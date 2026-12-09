# 재현 방법

기반 커밋 `9088b73`. 현장 참조는 `%LOCALAPPDATA%/ParkingPartialCount`와 기존 연구 캐시에 유지한다. Python, OpenCV, NumPy, SciPy, CUDA PyTorch, Ultralytics, Matplotlib 및 FFmpeg와 ffprobe가 필요하다. 모니터 원본은 10비트 HEVC로 CUDA에서 디코드했다.

- `$video`는 승인된 원본 모니터 영상, `$monitor`는 연구 77 모니터 검출 지표 JSON이다.
- `$weights`와 `$seg`는 로컬 `yolov8m.pt`, `yolov8m-seg.pt`다. 동결 검출의 주 가중치는 코드에서 SHA-256을 확인한다.
- `$history`는 기존 10초 집계 CSV다. 이전 Work JSON과 새 Work·자동 판정이 파일로 저장된 다음 채점에서만 읽는다.

```powershell
$study = "parking_reality_view/study-partial-count"
$public = "parking_reality_view/reports/parking-partial-count"
$local = "$env:LOCALAPPDATA/ParkingPartialCount"
$previous = "$env:LOCALAPPDATA/ParkingDirectCount/direct-count-sealed.json"
$archive = "$env:LOCALAPPDATA/ParkingRealityView82/full-v8m"

python "$study/native.py" $video $monitor "$local/native"
python "$study/plates.py" "$local/native" "$local/plates"
python "$study/plates.py" "$local/native" "$local/past-example" --past top_left 790
$env:YOLO_CONFIG_DIR = "$local/yolo-config"
$env:YOLO_OFFLINE = "true"
python "$study/detect.py" "$local/native" $weights $seg "$local/automatic-sealed.json"
python "$study/evaluate.py" $previous "$local/work-sealed.json" "$local/automatic-sealed.json" $archive $history "$local/native/source-timing.json" $public $local --seed 18
python "$study/local_cases.py" "$local/native" "$local/automatic-sealed.json" "$local/work-sealed.json" "$local/cases"
python "$study/media.py" $local $public
```

`work-sealed.json`은 Work의 재계수와 선택 사례, 대응 후보를 보관한 로컬 기록이다. 이 명령은 기존 Work 판정을 재작성하지 않는다. 기존과 새 관찰·자동 실행 파일의 SHA-256을 공개 지표에 저장한다. 원본의 선택 프레임은 PTS가 타깃을 초과하지 않는지 점검하며, 프레임별 PTS 검증표와 디코드 로그는 로컬에 남는다. 각 방식의 초기 이후 수량은 `18 + 현재 관측 − 최초 관측`이다. 자동 추론 입력에는 역사 수량이나 Work 좌표가 들어가지 않는다.

공개 영상은 실제 지표의 비교 화면 3장을 캡처한 12초 영상이다. 현장 픽셀이 나오는 추론 결과 영상은 로컬의 `detector-execution-local.mp4`다. 좌상·좌하·우하 진단 이미지와 원본 대 480×270 확대 비교 이미지도 로컬에 보관한다.

[게시 원칙](../../ARTIFACT_PUBLICATION_ko.md)
