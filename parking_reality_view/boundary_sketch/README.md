# BS01 재현
Python 3.12, NumPy, OpenCV, FFmpeg, 이전 VM01의 봉인된 공개 Y 패킷과 명부를 재사용한다. 모델·영상은 다시 실행하지 않는다. VM01_STORE, VM01_INPUTS를 해당 캐시 루트로 설정하면 된다. corpus.py는 public-private.json의 고정 SHA 및 모든 공개 Y 패킷의 기존 SHA를 검사하며 현장 패킷·사진·가중치는 열지 않는다. 원본 캐시를 가진 경우에만 원자료 재계산이 가능하다.
```
python -B parking_reality_view/boundary_sketch/test_bs.py
python -B parking_reality_view/boundary_sketch/run.py dev
python -B parking_reality_view/boundary_sketch/run.py test
python -B parking_reality_view/boundary_sketch/summarize.py
python -B parking_reality_view/boundary_sketch/demo.py
python -B parking_reality_view/boundary_sketch/check_bundle.py
```
[규약](PROTOCOL_ko.md) · [결과와 영상](../reports/boundary-sketch/README.md).
