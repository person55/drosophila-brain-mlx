# EXP-02R 웹 결과 형식

[분석과 재현](EXP-02R.md) · [화면](http://127.0.0.1:8765/restoration.html#focus)

GET 또는 HEAD /api/restoration은 `outputs/exp02r/results.json`만 제공한다. 심볼릭 링크와 20 MiB 초과 파일은 거부한다. ID는 문자열을 유지한다.

- tasks 배열은 order, gap, noise 순서다. base는 최종 학습 상태, original은 전체 복원한 원본이다. 표본은 기존 평가 24쌍, 탐색 64쌍 순서다.
- rows에 edge, source, target과 복원 대상 members가 들어 있다. metrics[과제][표본]의 correct는 정답 수, wins는 + 조건의 점수가 더 높은 시드 쌍 수, margin은 정답 부호를 곱한 점수 평균이다. delta = 복원 전 − 복원 후다. ci는 평균 차이의 보정 전 95% 구간이고 p와 q는 쌍별 방향의 부호검정과 Holm 보정이다. 기존 평가는 q가 null이다. changed는 한 발화라도 달라진 시행 수, flips는 판정이 뒤바뀐 시행 수다.
- controls는 묶음 크기 n마다 12개를 무작위로 복원한 결과다. range[과제][표본]은 delta의 최소, 중앙, 최대다.
- focus의 rows에는 후속 후보 3개와 기술 통계 3개가 들어 있다. correctDelta는 복원 전에서 후를 뺀 정답 수, correctCI는 비율의 차이다. correctP와 correctQ는 쌍별 정답 수 방향에 대한 부호검정과 Holm 보정이다. conditions는 같은 뉴런의 조건별 평균 발화 수, 정답 수, 평균 점수다. condition 0이 +, 1이 −다.
