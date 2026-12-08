# 연구 83 재현

연구 83 Git 루트에서 실행한다. GPU용 Python, OpenCV, FFmpeg, PyTorch·torchvision·Ultralytics 등 연구 82의 로컬 환경을 사용한다. 이전 출력 디렉터리는 입력으로 읽으며 새 실행은 별도 폴더에 작성한다. 현장 영상 및 결과 디렉터리는 외부 서비스에 동기화하지 않는다.

```powershell
$src="parking_reality_view/study83"
$cache=$env:LOCALAPPDATA
$r77="$cache/ParkingRealityView77"
$r78="$cache/ParkingRealityView78"
$r79="$cache/ParkingRealityView79"
$r80="$cache/ParkingRealityView80"
$r81="$cache/ParkingRealityView81"
$r82="$cache/ParkingRealityView82"
$out="$cache/ParkingRealityView83-reproduce"
$parking="D:/PRIVATE/parking_slot_engine"
$legacy="$parking/user_data/autonomous_research"
$py="$legacy/venv/Scripts/python.exe"
$monitor="$r77/study77-original/metrics.json"
$video=(Get-Content "$legacy/new_local_support_54_01/FROZEN_EVIDENCE.json" -Raw | ConvertFrom-Json).source_paths.video
$env:PYTHONPATH="$PWD/parking_reality_view;$PWD/parking_reality_view/study79;$PWD/parking_reality_view/study80;$PWD/parking_reality_view/study81;$PWD/parking_reality_view/study82;$out/deps;$r82/deps;$r79/deps"
$env:YOLO_OFFLINE="true"
$env:YOLO_CONFIG_DIR="$out/yolo-config"
$env:PYTHONUTF8="1"
& $py -m pip install --target "$out/deps" --no-deps scikit-learn==1.9.1 threadpoolctl==3.8.0 joblib==1.6.0 cloudpickle==3.1.3 narwhals

& $py -B -m unittest discover -s $src -v
& $py -B "$src/observe83.py" $video $monitor "$parking/yolov8m.pt" $r81 $r82 "$out/observations"
& $py -B "$src/space83.py" "$out/observations" $r78 $r79 $r80 "$out/maps"

# 운영자 좌표와 역사 집계는 앞의 관측과 지도 생성 완료 뒤 평가에만 열린다.
& $py -B "$src/input_audit83.py" $out $r81 $r82 $monitor $parking --execute
& $py -B "$src/evaluate83.py" "$out/maps" "$out/observations" $r80 $r81 $r82 $monitor "$out/evaluation-final"
& $py -B "$src/incremental83.py" $out
& $py -B "$src/tracks83.py" "$out/evaluation-final" "$out/vehicle-traces"
& $py -B "$src/deliver83.py" "$out/maps" "$out/evaluation-final" $r82 "$out/reality-view"
& $py -B "$src/review83.py" "$out/observations" $r82 "$out/reality-view/review"
& $py -B "$src/summarize83.py" $out
```

`observations/manifest.json`은 추론 환경과 실제 적용 설정을, `observations/<CCTV>.jsonl`은 직접 관측과 결합 입력을 저장한다. `maps/<CCTV>/<모드>/graph.json`과 `masks.npz`는 생성 근거를 포함한다. `initial` 지도만 연구 83 실시간 모사에서 적용된다. `evaluation-final/<CCTV>-historical.json`은 평가용 운영자 좌표와 집계 비교를 제공한다. `metrics.json`은 대표 결과, 비교군, 실행 지표 및 미검증 항목을 합친다.

`reality-view/index.html`에서 카메라를 바꾸거나 시연 위치로 이동할 수 있다. 오른쪽 차량을 클릭하면 CCTV 상자와 원 영상 좌표가 강조된다. 오프라인 지도는 전 영상으로 생성한 가설을 보여준다. 각 패널의 `initial.obj`와 `offline.obj`는 정규화된 기능적 메시, `camera-vs-space.png`는 비교 이미지다. 매핑 소프트웨어는 Blender나 수작업 모델에 의존하지 않는다. 브라우저는 인터넷 연결 없이 로컬에서 전체 영상과 모델을 재생한다.
