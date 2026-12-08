# 연구 82 재현

작업 디렉터리는 연구 82의 Git 루트다. 기존 `ParkingRealityView77`–`81` 작업 결과를 그대로 참조한다. `$stage`는 이 실행만 쓰는 새 로컬 폴더다. PyTorch, torchvision, CUDA, Ultralytics, OpenCV, FFmpeg, matplotlib, NumPy, psutil이 있는 GPU용 Python을 지정한다. Ultralytics 8.4.191의 `quantize=16` 설정을 사용한다.

```powershell
$src="parking_reality_view/study82"
$r77="$env:LOCALAPPDATA/ParkingRealityView77"
$r78="$env:LOCALAPPDATA/ParkingRealityView78"
$r79="$env:LOCALAPPDATA/ParkingRealityView79"
$r80="$env:LOCALAPPDATA/ParkingRealityView80"
$r81="$env:LOCALAPPDATA/ParkingRealityView81"
$stage="$env:LOCALAPPDATA/ParkingRealityView82-reproduce"
$parking="D:/PRIVATE/parking_slot_engine"
$previous="$parking/user_data/autonomous_research"
$py="$previous/venv/Scripts/python.exe"
$monitor="$r77/study77-original/metrics.json"
$labels="$parking/sample_ground_truth.csv"
$engine="$previous/repository"
$freeze="$previous/independent_generalization_76_01/ENGINE_FREEZE.json"
$video=(Get-Content "$previous/new_local_support_54_01/FROZEN_EVIDENCE.json" -Raw | ConvertFrom-Json).source_paths.video
$publicLabels="$r80/kitti/data_object_label_2.zip"
$env:PYTHONPATH="$PWD/parking_reality_view;$PWD/parking_reality_view/study79;$PWD/parking_reality_view/study80;$PWD/parking_reality_view/study81;$r79/deps;$stage/deps"
$env:YOLO_OFFLINE="true"
$env:YOLO_CONFIG_DIR="$stage/yolo-config"
$env:PYTHONUTF8="1"
New-Item -ItemType Directory -Force "$stage/weights","$stage/deps" | Out-Null
& $py -m pip install --no-deps --target "$stage/deps" sahi==0.11.36 spandrel==0.4.2 pybboxes terminaltables fire shapely safetensors tqdm pyyaml termcolor einops
```

모델 파일은 로컬에 준비한다. 다운로드를 실행하면 모델과 공개 데이터만 내려받는다. 모든 연구 결과 폴더에는 현장 영상과 유사한 민감도로 대우해야 할 추적 좌표와 스틸 이미지가 포함될 수 있다.

```powershell
$urls=@{
 "yolov8n-seg.pt"="https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-seg.pt"
 "rtdetr-l.pt"="https://github.com/ultralytics/assets/releases/download/v8.3.0/rtdetr-l.pt"
 "RealESRGAN_x2plus.pth"="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"
 "RealESRGAN_x4plus.pth"="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
 "SwinIR_x4.pth"="https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth"
 "basicvsr_plusplus.pth"="https://download.openmmlab.com/mmediting/restorers/basicvsr_plusplus/basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth"
}
foreach($p in $urls.GetEnumerator()) {
    curl.exe -fLsS --retry 2 $p.Value -o "$stage/weights/$($p.Key)"
    if ($LASTEXITCODE) { throw "Download error $($p.Key)" }
}
git clone --filter=blob:none --no-checkout https://github.com/open-mmlab/mmagic.git "$stage/mmagic"
git -C "$stage/mmagic" sparse-checkout set mmagic/models/editors/basicvsr_plusplus_net mmagic/models/editors/basicvsr mmagic/models/archs mmagic/models/utils
git -C "$stage/mmagic" checkout 0a560bba9b79ebe78574e1d4cbbdd0e798e63568
```

모델 `yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt`, `yolov8m-seg.pt`, `yolov8l.pt`는 연구실 기존 프로젝트 루트에서 읽고, `yolo26{n,s,m,x}-seg.pt`는 기존 `yolo26_detector_comparison_01/weights`에서 읽는다. 새 가중치를 사용할 경우 실제 적용 SHA-256을 비교한다. 깨끗한 분할과 숫자 일치를 확인하려면 동일 GPU 및 라이브러리 버전을 사용한다. 스윕은 단일 시각 3장 배치, 영상 연동은 연속 4시각 12장 배치여서 미세한 수량 차이가 생길 수 있다.

```powershell
& $py -B -m unittest discover -s $src -v
& $py -B "$src/frames82.py" $video $monitor "$stage/frames"
& $py -B "$src/detect82.py" "$stage/frames" $monitor "$stage/weights" $parking "$stage/dev" --dev
$core="r81,n640,n960,n1280,n1536,raw,native,contrast,glare,bicubic2,bicubic4,lanczos2,lanczos4,temporal_denoise,temporal_sr,esr2,esr4,swin4,sahi2,sahi3,sahi_overlap,sahi_nmm,sahi_soft,sahi_adaptive,esr2_sahi,v8s,v8m,v8l,v8m_seg,v26n,v26s,v26m,rtdetr,n_native_seed,v26m_640"
& $py -B "$src/detect82.py" "$stage/frames" $monitor "$stage/weights" $parking "$stage/sweep" --arms $core
& $py -B "$src/detect82.py" "$stage/frames" $monitor "$stage/weights" $parking "$stage/factorial-followup" --arms "v8m_r77,v8m_r77_480,n_960_source_highconf"
& $py -B "$src/basic82.py" "$stage/mmagic" "$stage/weights/basicvsr_plusplus.pth" "$stage/frames" "$stage/basic-final"
& $py -B "$src/basic_eval82.py" $stage
& $py -B "$src/mask82.py" $stage "$stage/weights" $parking
& $py -B "$src/structure82.py" $stage
& $py -B "$src/object_review82.py" $stage

& $py -B "$src/get_kitti82.py" "$stage/public-images"
& $py -B "$src/get_kitti82.py" "$stage/public-train" --train
& $py -B "$src/public82.py" "$stage/public-images" $publicLabels "$stage/weights" $parking "$stage/public-eval"
& $py -B "$src/adapt82.py" "$stage/public-train" "$stage/public-images" $publicLabels "$parking/yolov8n.pt" "$stage/adaptation"

& $py -B "$src/full82.py" $video $monitor "$stage/weights" $parking $r81 "$stage/full-v8m" --arm v8m
& $py -B "$src/full82.py" $video $monitor "$stage/weights" $parking $r81 "$stage/full-v26m" --arm v26m
& $py -B "$src/legacy82.py" $engine $freeze "$stage/legacy-native-final" --historical-exact-rois

# 추론 후에만 역사 수량 라벨을 열고 평가한다.
& $py -B "$src/audit81.py" $r78 $r79 $r80 $r81 $engine $monitor $labels "$stage/audit81"
& $py -B "$src/score82.py" $stage $r81 $engine $monitor
& $py -B "$src/development82.py" $stage
& $py -B "$src/score82.py" $stage $r81 $engine $monitor
& $py -B "$src/compare_video82.py" $stage "$stage/comparison-clips"
& $py -B "$src/deliver82.py" $stage $r81 "$stage/viewer-final" --restoration-video
```

동결 엔진 실행을 위한 앞 단계에서는 기존 프로젝트의 역사 모델, 네이티브 배정 모듈 및 설정 SHA를 확인한다. `--historical-exact-rois`는 같은 모니터 영상과 동일한 기존 ROI가 주어진 TEST_ONLY 재현에만 적용한다. 원 엔진의 소스, 검출기, 분류 및 점유 상태 판단은 수정하지 않는다. 패널 경계 겹침 때문에 기존 ROI가 최신 독립 영상 등록 검사에서 거부되는 점을 고려한 재현 경로다.

`viewer-final/index.html`은 선택한 검출기와 생애주기 결과를 탐색할 수 있는 오프라인 뷰어다. `restoration.html`에서는 20개 조건의 동일 시각 이미지와 비교 영상을 열 수 있다. `metrics.json`은 집계 지표이고 `count-timeseries.json`은 반복 사용 역사 표본의 예측과 정답이다. `evaluation-only-annotation-queue.json`은 평가 전용 이미지 목록이며 모델 학습, 후보 선택, 공간 추론 입력에서 제외한다.
