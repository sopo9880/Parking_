# TFO01 | 독립 노출의 미세 무늬 비교
[규약](PROTOCOL_ko.md) · [결과](../reports/burst-focus/README.md). 원본 공개 정지사진을 보관한 로컬에서 study.py → demo.py. 코드와 집계·시연만 있는 새 복제본: `python -B parking_reality_view/burst_focus/verify.py`.

로컬 단일 쌍 검사: `python -B parking_reality_view/burst_focus/inspect_pair.py first.jpg second.jpg`. 동일 크기·시야 두 장을 읽어 네 구역마다 상대 흐림 의심 또는 미확인만 출력한다. 두 파일이 완전히 같으면 모든 판단을 보류한다. 전송·픽셀 저장·번호판 판독 없음. 서로 다른 두 파일이 신선하거나 독립된 노출이라는 인증은 아니다. Python, OpenCV, NumPy. 운영 경보나 자동 제어에 직접 사용하지 말 것.

