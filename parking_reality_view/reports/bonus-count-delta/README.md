# 번외 연구 · 초기 차량 수 기반 증감 카운팅

20분 30초 전체 영상을 검증했다. 실제 집계 경계가 미확인인 영상에서 증감 카운터는 최초 18대를 유지했다.

| 산출물 | 내용 |
|---|---|
| [연구 보고서](report.md) | 비교 판정, 범위 감사, 합성 실패 유도 |
| [지표 JSON](metrics.json) | 역사 123개 표본, 합성 17개, 실행 측정 |
| [차량 수 비교](vehicle-count-comparison.png) · [누적 오차](cumulative-error.png) | A~E 비교, 누락 오차 누적 |
| [장면 경계 사례](event-case-summary.png) | 실제 영상에서 나온 집계 제외 후보 요약 |
| [테스트 UI](test-ui.html) · [브라우저 실행 화면](test-ui-screen.png) · [실행 시연 MP4](test-ui-demo.mp4) | 현장 영상 픽셀을 제외한 실제 UI 실행 |
| [재현 방법](REPRODUCE.md) | 최초 수량 입력, 사후 평가와 로컬 검수 |

현장 영상, 차량 경계 검수 이미지와 전체 상세 감시 로그는 로컬에 보관한다. [전체 연구 인덱스](../README.md)
