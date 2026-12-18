# BLH01 코드
[사전등록](PROTOCOL_ko.md) · [결과](../reports/bay-heatmap/README.md). Python, NumPy, SciPy, ffmpeg/ffprobe로 공개 집계·시험·영상 검산: `python -B parking_reality_view/bay_heatmap/verify.py`. 연구 자료가 설치된 연구 PC에서는 predict.py(훈련→CNR1 선택→보류 봉인), score.py(보류 주석 채점) 순서다. 설치된 고정 ResNet18을 사용하며 학습한 계수나 원본 사진은 배포하지 않는다. 기존 cache의 H 검출 결과를 재사용했으며 새 검출 실험은 아니다.
