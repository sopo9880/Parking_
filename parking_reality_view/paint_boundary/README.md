# PBL01 재현
[현장 대체가 아닌 공개 자료 결과](../reports/paint-boundary/README.md) · [연구 규약](PROTOCOL_ko.md) · [MetaPKLot 공식 자료](https://github.com/DSBD-Research/MetaPKLot-Dataset) · [기존 VM01 공개 이미지·마스크 지문](../reports/vehicle-masks/public-fingerprints.json).
1. 로컬에 VM01의 공개 원본 이미지 캐시와 공개 H 예측을 준비한 뒤 이 디렉터리에서 `python -B predict.py`. 데이터셋 이용 조건을 따른다. 각 시야의 관측 8장으로 후보를 내고 PBL01_STORE의 개인 파일에만 지도 좌표를 보관한다. 선택하지 않은 사진/배치의 GT는 참조하지 않는다.
2. MetaPKLot의 original/spots CNRPark-EXT cam1~9와 PKLot/ufpr05 아카이브를 로컬에서 별도로 준비하고 `python -B score.py`. 사진 크기·키를 검증한다. CPU Python·OpenCV·NumPy·SciPy 필요. precision 방향과 recall 방향의 허용 거리를 각각 대조한다.
3. 공개 파일만 검산하려면 저장소 루트에서 `python -B parking_reality_view/paint_boundary/verify.py`. ffmpeg/ffprobe, NumPy/OpenCV/SciPy 사용. 공개 집계에서 카메라 평균과 모든 기준을 재계산하고 6개 테스트와 합성 영상을 전부 디코드한다. 원자료 없이 공개 검산만으로 영상 인식 정확도를 새 현장에서 다시 측정한 것은 아니다.

