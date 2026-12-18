# EXP-02 웹 결과 형식

[실험 설계와 측정값](EXP-02.md) · [실시간 3D API](WEB_API.md) · [판별 화면](http://127.0.0.1:8765/experiment.html)

서버는 `GET /api/experiment2`와 HEAD에만 응답한다. 요청마다 `outputs/exp02/dashboard.json` 한 파일을 읽으며, 결과를 브라우저 캐시에 보관하지 않는다. 파일이 없거나 20 MiB를 초과하면 404, 다른 메서드는 405로 처리한다. 실험 스크립트가 임시 파일을 완성한 뒤 교체한다. 페이지를 열어도 계산이나 학습을 실행하지 않는다.

| 필드 | 의미 |
| --- | --- |
| experiment, version, durationMs | EXP-02, v630, 192 ms |
| trainPairs, fitPairs, testPairs | 과제마다 학습 전체 16쌍 중 판별기 8쌍과 회로 조정 8쌍을 분리한다. 주 평가에는 24쌍을 쓴다. |
| stages | 0 원본, 1 순서, 2 간격, 3 방해, 4 부분 복원, 5 전체 복원 |
| partialSource, partialRestored, restored | 부분 복원의 기준 단계, 부분 복원의 발화 기록 일치, 전체 복원의 발화 기록 일치. 이번에는 1단계로 되돌렸다. |
| weights, changed, totalEdges | 각 변경 연결의 출발 id, 도착 to, 6단계의 부호 있는 유효 가중치 values. 단계별로 원본과 다른 연결 수와 전체 수. |
| tasks | 순서 order, 간격 gap, 방해 noise. positive와 negative는 두 조건 이름이다. |
| tasks[].accuracy, margin, ci | 단계별 정답 비율, 정답 부호와 점수를 곱한 평균, 최종에서 원본을 뺀 정확도 차이의 시드 쌍 부트스트랩 95% 구간 |
| controls | 입력 제외 총발화 total, 16 ms 구간 합계 time, 뉴런별 구간 합계 cellsTime, 재배선 시드 0의 별도 판별기 shuffle |
| controls.shuffleCells, controls.shuffleSpikes | 재배선 판별기 특징 수와 주 평가 비입력 발화 수. 특징이 없으면 shuffle 값은 null이다. |
| pairWins | 한 쌍에서 양의 점수가 음의 점수보다 엄격히 높은 쌍의 수. 과제 수준에서는 최종 회로의 차단 전, 뉴런 수준에서는 차단 후 수치다. confirmation에도 같은 기준을 적용한다. |
| stepCI | 순서 학습 직후에서 원본을 뺀 차이와 최종에서 순서 학습 직후를 뺀 차이의 95% 구간 두 개 |
| cells | 과제별 판별 뉴런. base와 final은 조건별 평균 발화 수, rate는 최종 회로에서 1회 이상 발화한 시행 비율이다. 각 배열은 양의 조건과 음의 조건 순서다. |
| coef, drop, blocked, mn9Delta | 표준화한 발화 수의 판별 계수, 계수 제거 전후의 정확도 차이, 출력을 차단한 뒤의 절대 정확도, 차단으로 인한 MN9 평균 발화 수 변화. 차단 미실시 값은 null. |

## 전 뉴런 검색

`neurons.ids`에는 127,400개 ID를, `neurons.inputs`에는 직접 자극한 21개를 십진 문자열로 저장한다. 숫자로 변환하면 정밀도를 잃는다. `neurons.active[id][과제][단계]`에 양의 조건 평균 발화 수, 발화 확률, 최초 발화 시각(ms), 이어서 음의 조건 세 값이 들어 있다. 0~5단계 뒤에 재배선 0이 6번으로 붙는다. 최초 시각은 시행 시작부터 세며 발화한 시행에서만 평균을 구한다. 발화가 없는 조건의 시각은 null이다. 전체 목록에 있지만 active에서 생략된 ID는 모든 표시 조건에서 발화하지 않았다. 이때 두 조건 모두 [0, 0, null]로 읽는다. 전체 목록에 없는 ID는 조회 오류로 표시한다.

## 추가 검증

선택 항목 `confirmation`은 새 시드 32쌍의 검증이다. tasks의 accuracy는 원본, 순서 학습 직후, 최종 단계 순서의 세 값이다. ci는 최종과 원본의 정확도 차이 구간이다. cells의 mean, rate, without, blocked, blockCI는 최종 회로에서 조건별 발화 수와 확률, 계수 제거 후 정확도, 출력 차단 후 정확도, 차단 후에서 차단 전을 뺀 차이의 95% 구간이다. 방해 과제의 orderTransfer는 일반 순서 판별기를 그대로 적용한 세 단계의 정확도다. 모든 확률과 정확도는 0~1 사이 소수로 저장한다.
