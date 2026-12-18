# 초파리 연결망 개발과 실험 기록

[EXP-02R 연결 복원과 추가 검증](EXP-02R.md) · [복원 화면](http://127.0.0.1:8765/restoration.html#focus)

[EXP-02 판별 실험](EXP-02.md) · [결과 화면](http://127.0.0.1:8765/experiment.html) · [결과 형식](EXP02_API.md)

2026-12-17 KST · 기준 커밋 `e417b33` · [역할과 원칙](../AGENTS.md) · [웹 API](WEB_API.md)

[EXP-04 전신 시뮬레이션과 Windows 재생](EXP-04.md) · [맥미니에서 3D 보행 보기](http://127.0.0.1:8765/body.html)

## 먼저 실행하기

이 맥에서 `make serve`를 실행하고 [로컬 화면](http://127.0.0.1:8765/)을 연다. 첫 화면은 [3D 해부학](3D_API.md)이다. 전기생리에서 원본 시드 0, 100 Hz, 1초 전체를 확인한 뒤 재생 버튼으로 처음부터 따라간다. 재배선 0과 무자극을 차례로 선택하면 입출력 차이를 볼 수 있다. 학습에서는 별도 저장한 출력층 A·B를 비교한다. 종료는 서버 터미널에서 Ctrl+C를 누른다. 포트가 사용 중이면 `make serve PORT=8766`과 같은 방식으로 바꾼다.

| 명령 | 필요한 것과 결과 |
| --- | --- |
| `make prepare` | 원천 파일 체크섬을 검사하고 누락된 팩을 만든다. 현재 맥에는 준비되어 있다. |
| `make -j2 check` | Python 테스트와 브라우저 스크립트 검사를 병렬로 수행한다. |
| `make verify` | 실행 중인 서버와 이 맥의 EXP-01 보관본을 표본 대조한다. |
| `make verify-exp02r` | 복원 웹 API, 139,392개 탐색 점수, 후속 8,192회 발화 기록과 통계를 대조한다. 원시 기록은 `outputs/exp02r`에 있으며 백업에 포함한다. |
| `make atlas` | EXP-01 원본과 전용 환경을 준비한 뒤 3D 자료를 다시 만든다. [준비 절차](3D_API.md)를 먼저 확인한다. |
| `make verify-atlas` | 현재 서버의 3D 파일 6개, 좌표·ID·해시 및 두 과제의 최종 가중치를 검증한다. |
| `make backup` | 지정한 외장 SSD에 시점별로 검증한 백업을 한 벌 추가한다. |
| `make exp02 EXP02_OUT=outputs/exp02-fresh` | 비어 있는 새 경로에 기준선, 가중치 조정, 복원, 차단, 새 시드 검증을 실행한다. 이미 존재하는 경로에는 쓰지 않는다. |
| `make verify-all` | 100 Hz 원본과 재배선의 모든 시행을 검증한다. 포트를 바꿨다면 같은 PORT 값을 붙인다. |

[실험 결과와 해석](EXP-01.md)

## 저장 위치와 용량 관리

2026-12-17 합의. 작업 폴더 전체는 맥미니 내부 SSD에 유지한다. 기존 파일은 옮기지 않는다.

| 위치 | 용도 |
| --- | --- |
| 내부 `~/Projects/drosophila-brain-mlx` | 코드, 가상환경, 원본 팩, 3D 표시 자산, 현재 시행의 발화 기록과 출력층 결과 |
| 외장 `outputs/dev/private/backup.json`에 지정된 경로 | 전 뉴런 막전위 시계열, 장기 보관용 학습 체크포인트, 완료한 대규모 실험 사본 |

- 현재 EXP-01 기록은 약 4.8 MiB다. 측정 당시 내부 여유 공간은 약 334 GiB, 외장은 약 979 GiB였다. 사용 가능 용량은 실행 시점에 다시 확인한다.
- 연결 14,687,178개의 가중치만 FP32로 따로 저장하면 한 벌당 약 58.75 MB다. 전 뉴런의 막전위를 0.1 ms 간격으로 FP32로 기록하면 모의 1초마다 약 5.096 GB다. 학습 상태, 부가 정보와 압축에 따라 실제 크기가 달라진다.
- 대용량 기록을 시작할 때 외장 디스크가 마운트됐는지 확인한 후 실행별 디렉터리를 지정한다. 연결되지 않으면 내부에 같은 이름의 폴더를 만들어 쓰지 않는다. 외장에 보관한 데이터의 경로, 조건, 생성일, 해시는 로컬 기록에 남긴다.
- 외장 경로 아래의 `snapshots/`에는 검증한 시점별 백업을, `recordings/`에는 대용량 시계열을, `checkpoints/`에는 장기 보관용 가중치를 둔다.
- 현재 실험은 내부에서 계속 실행한다. 대용량 기록은 아직 켜지 않았고 외장 드라이브에 자동 이전하는 작업도 등록하지 않았다.

### 시점별 백업과 복구

백업 위치는 Git에서 제외한 `outputs/dev/private/backup.json`에 둔다. `volume`은 macOS의 외장 볼륨 절대 경로, `uuid`는 해당 볼륨의 UUID, `location`은 그 안의 백업 폴더 상대 경로다. `location` 아래 `snapshots` 폴더를 사용한다. 비공개 노션 주소는 맥미니의 `outputs/dev/private/links.md`에서 찾을 수 있다. 전체 백업에는 이러한 로컬 설정과 EXP-04 시행 기록도 포함된다.

기록이 끝나고 파일 쓰기가 멈추면 맥미니에서 `make backup`을 실행한다. `tools/backup_project.py`는 외장 볼륨 UUID와 마운트 위치를 확인한다. 현재 소스와 문서, Git 이력 번들, 원본 데이터와 연결망 팩, EXP-01, EXP-02와 체크포인트, 3D 원자료·표시 파일과 갤러리, 검증 증거를 복사한다. 가상환경, 캐시, 개발 서버 임시 링크, 모델 실행 로그와 인증 설정은 제외한다. 새로운 대형 실험 폴더는 별도로 보관하고 복사 대상은 스크립트의 `INCLUDE`에서 확인한다.

파일별 SHA-256 대조와 Git 번들 검증을 통과하면 `snapshots/날짜-시각+0900/`이 생긴다. 기존 백업은 유지한다. 중단된 사본은 `.partial-`로 시작한다. 로컬 `outputs/dev/backups/`에 저장한 목록과 요약 해시로 사본을 다시 검증할 수 있다. `recordings/`와 `checkpoints/`에만 저장한 원본은 사본이 한 개뿐이므로 별도 복제할 때까지 백업으로 세지 않는다.

복구할 때는 시점 폴더에서 `shasum -a 256 -c SHA256SUMS`를 실행한다. 새 빈 경로에 `git clone history.bundle 새경로`로 이력을 복구한 뒤 시점 폴더의 파일을 숨김 파일까지 복사한다. `history.bundle`과 `SHA256SUMS`는 제외한다. 아래 절차대로 가상환경을 다시 만들고 `make -j2 check`, `make serve`, 별도 터미널에서 `make verify-atlas`를 실행한다. 기존 작업 폴더를 덮어쓰지 않는다.

## 개발 전 상태

첫 질문은 가중치를 학습시키지 않고 우측 당 수용 뉴런을 자극하면 어떤 뉴런이 언제 발화하는가이다. 공개 FlyWire v630 기반 모델에 고정된 시냅스 수와 부호, 기존 LIF 동역학을 적용한다. 127,400개 뉴런과 14,687,178개 방향성 연결을 계산한다. 생체 관측과 행동 예측은 이번 실험 범위 밖이다.

| 경로 | 용도 |
| --- | --- |
| `src/lif/compile_pack.py`, `verify_pack.py`, `shuffle_pack.py` | 원본 변환, 검증, 차수 보존 재배선 |
| `src/lif/core.py`, `stimulus_flybrain.py`, `engine_fused.py` | 파라미터, 입력 순서, MLX·Metal 시뮬레이션 |
| `src/lif/experiment.py`, `control_demo.py`, `activity_film.py` | 기존 실험·대조군·활동 내보내기 |
| `tests/`, `bench/`, `docs/` | 자동 테스트, 기존 성능 기록, 문서 |
| `data/pack/v630*` | 원본과 재배선 0~4의 로컬 팩 |
| `outputs/exp01/baseline/` | 복원된 180회 Parquet, 요약 CSV, 매니페스트, 검토 기록 |
| `outputs/dev/logs/` | 설치·데이터·모델 확인 로그 |
| `src/lif/web_api.py`, `tests/test_web_api.py`, `web/` | 로컬 서버, 서버 테스트, 브라우저 화면 |
| `tools/verify_web.py`, `outputs/dev/qa/` | 독립 검증기, 실행 증거와 화면 캡처 |

## 확인한 개발 환경

이 맥의 Python 3.13.18 가상환경은 `.venv`다. MLX 0.32.5의 GPU 인식, NumPy 2.5.5, PyArrow 26.0.1, Brian2 2.11.0, pytest 9.2.0과 Node 26.13을 확인했다. 저장소에서 다음 순서로 다시 구성할 수 있다. uv가 없으면 `outputs/dev/bootstrap/bin/uv`에 설치한 로컬 사본을 쓸 수 있다.

```sh
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -c tools/requirements-mac-py313.txt -e '.[dev,reference]'
bash tools/fetch_upstream.sh
.venv/bin/python -m lif.compile_pack
.venv/bin/python -m lif.verify_pack
for i in 0 1 2 3 4
do
  .venv/bin/python -m lif.shuffle_pack --pack data/pack/v630 --seed "$i"
done
```

위 명령은 빈 환경을 위한 절차다. 현 환경은 이미 원본 자료 체크섬 8개, 원본 팩 구조, 여섯 팩의 배열 파일 24개와 EXP-01 보관본의 SHA-256 일치를 확인했다. 현재 팩을 덮어쓸 필요가 없다. 데이터와 결과 파일은 로컬에 유지한다.

## 병렬 개발 순서

1. 관리자가 API와 역할을 고정한다. 같은 디렉터리에서 서로 다른 파일만 작성한다.
2. Claude Opus 5.5 xhigh가 서버와 서버 테스트를, Codex Astra 6.3 xhigh가 브라우저 시각화를 동시에 구현한다. 각각 `claude --model claude-opus-5-5 --effort xhigh`와 `gpt-6.3-astra`의 xhigh 설정을 쓴다.
3. 관리자가 실제 API 응답과 기존 시행 기록을 대조하고 브라우저를 조작한다. Claude Fable 5.2 xhigh가 `claude --model claude-fable-5-2 --effort xhigh`로 코드와 실행 증거를 독립 검증한다. 수정은 각 담당자가 하고 검증을 반복한다.
4. 새로운 자료가 필요한 경우에만 Claude Sonnet 5.5 xhigh가 조사하고 Claude Opus 5.5 xhigh가 출처와 해석을 검증한다. 검증 전에는 연구 내용을 채택하지 않는다.

### 다음 작업을 나눠서 실행할 때

로컬 `outputs/dev/task.md`에 목표, 변경 범위, 유지해야 할 조건, 검사 방법을 쓴다. 파일 경로를 바꾸려면 `TASK=경로`를 전달한다. 아래 명령만 로그인한 모델을 호출하며 실행별 결과와 오류는 `outputs/dev/runs/`에 남는다. 개발과 검증 사이에는 관리자가 웹 서버를 최신 코드로 다시 열고 검사 결과와 화면을 `outputs/dev/qa/`에 기록한다.

| 명령 | 호출 순서 |
| --- | --- |
| `make -j2 develop` | Opus와 Astra가 동시에 작업한다. 한쪽만 바꿀 때는 `make backend` 또는 `make visualization`을 쓴다. |
| `make review` | Fable이 구현 및 검사 증거를 읽고 판정한다. |
| `make research` | 추가 조사가 필요한 경우에만 Sonnet이 조사한 뒤 Opus가 검증한다. |

검증이 실패하면 조건과 기대값·실제값을 남긴다. 계산·API는 Opus, 화면은 Astra, 검증기 자체는 Fable에 되돌린다. 수정 후 실패한 조건과 전체 회귀 검사를 다시 실행한다. 모델 호출이 실패하면 해당 실행의 로그를 확인한다. 병렬 실행 중 공통 명세가 바뀌면 관리자가 같은 명세를 양쪽에 전달한다.

## 엔진 벤치마크

M5 Pro에서 `.venv/bin/python -m lif.benchmark --rate-hz 100 --seed 0 --repeat 3 --edge-split 1 --ticks 10000 --stimulus sugar --out outputs/dev/qa/benchmark.json`으로 측정했다. 1초 모사에 fused 엔진은 세 번 중 최단 0.1715초, MLX 보고 최대 메모리 651 MB였다. 네 엔진의 최종 상태와 발화 수가 일치했다. 벤치마크는 별도의 splitmix64 입력 2,133개와 기록을 생략한 계산을 쓴다. 웹의 시드 0은 NumPy 입력 2,130개와 발화 기록을 쓰므로 서버 응답 시간과 실험 비교에는 별도 측정값을 사용한다.

## 검증 기록

**초기 2D 화면 및 실험 검증 완료** · 원천 파일 체크섬 8개와 팩 배열 24개가 일치했다. Python 테스트 303개가 통과했다. 별도 MaleCNS 이름 데이터가 필요한 1개를 건너뛰었다.

- Fable의 독립 검증기에서 206개 검사가 통과했다. 여기에는 100 Hz 180회와 무자극, 입력 오류, 초기화 확인이 포함된다. 50·150·200 Hz의 90회에서도 발화 시각·ID와 펄스가 모두 일치했다.
- 1440 × 900 및 390 × 844 화면에서 표시를 확인했다. MN9 선택, 시간 이동, 재생·정지, 조건 연속 변경, 불일치 응답을 확인했다. 누적값은 선택 시점 직전까지 합산한다. 뉴런 정보의 ‘최초’는 시뮬레이션 시작 기준이다. 실험표의 첫 반응은 첫 외부 펄스 기준이다.
- Fable 검토에서 재배선의 평균 범위 하한을 370.77회로 정정했다. Opus가 대기열과 잘못된 경로에 대한 테스트를 수정했다. 수정 후 전체 검사를 다시 실행했고 Fable이 통과로 판정했다.
- M5 Pro에서 엔진 단독 벤치마크의 1초 계산 최단 시간은 0.1715초, MLX 최대 메모리는 651 MB였다. 추가 빈도 90회에서 JSON 전송까지 포함한 로컬 요청의 중앙값은 0.212초였다. 벤치마크와 웹은 입력 생성기 및 기록 범위가 다르다.
- 증거 파일은 `outputs/dev/qa/`의 `check.txt`, `verify-final.txt`, `compare-final.txt`, `browser.json`, `desktop.png`, `mobile.png`, `signoff.md`에 있다.

[출력층과 학습 해석](LEARNING.md)에서 후속 분석과 한계를 볼 수 있다. 읽기 전용인 원본 네트워크에 학습 결과를 쓰지 않는다. 장비를 추가할 때는 Windows PC에서 보관한 이벤트 기록과 브라우저 표시를 따로 대조할 수 있다. 현재 MLX 서버는 맥미니에서만 실행하며 외부에 포트를 열지 않는다.

## 비교 기준

우측 당 수용 뉴런 21개, 100 Hz, 1초, 0.1 ms 간격, 시행 시드 0~29를 쓴다. 각 재배선 팩에도 동일한 자극을 준다. 무자극은 대상 배열을 비운다. 입력 펄스와 입력 뉴런의 발화, 나머지 뉴런의 발화를 구분한다. 웹은 단일 시행을 표시한다.

- 원본 시드 0에서 총 10,401회, 재배선 0에서 2,569회, 무자극에서 0회가 기준이다.
- 원본 30회 모두 MN9이 발화했다. 평균 67.3 Hz, 표본 표준편차 5.59 Hz다. 30회 합집합에서 활성 뉴런은 408개, 입력을 제외하면 387개다.
- 재배선 다섯 종류의 150회에서 MN9 발화는 관찰되지 않았다. 이 결과의 범위는 위 조건에 한정한다.
- API는 매 시행 초기화한다. 기존 일괄 실험을 다시 할 때는 출력 파일을 분리하고 반복 간 시드 구간이 겹치지 않게 한다. 초기 2D 화면은 개념 배치였다. 3D에서는 FlyWire v630 참조점과 골격 표본을 사용한다.

## 3D 전환 검증

[사용법과 자료 출처](3D_API.md) 및 [해석 사례](LEARNING.md)를 확인한다. Sonnet 조사와 Opus 검토 후에 Opus가 API를, Astra가 지도와 화면을 병렬 구현했다. Fable이 제기한 재배선 조건의 출력 부호 누락과 음수 계수 선택 표시를 수정했다. 관리자 실행 검사 후 Fable이 통과로 판정했다. Python 332개 통과, MaleCNS 1개 제외. 독립 검토 원문은 `outputs/dev/qa/3d-fable.md`, 최종 판정은 `outputs/dev/qa/3d-signoff.md`에 있다.

## 가중치 균형과 감각 통합

[EXP-03 실험 기준](EXP-03-plan.md) · [실험 결과와 재현 방법](EXP-03.md) · [가중치 비교](http://127.0.0.1:8765/balance.html) · [감각 반응](http://127.0.0.1:8765/balance.html#sense)

기존 결과는 `outputs/exp03/`에 있다. 서버 실행 중 `make verify-exp03`으로 원시 발화에서 정답률과 통계를 다시 계산하고 내려받은 결과와 대조한다. 새 실험은 사용하지 않은 경로를 `EXP03_OUT`으로 지정한다.

[전신 모델을 위한 Rust 도입 검토](RUST-REVIEW.md)에서 EXP-03의 발화 집계와 MLX 중간 결과 읽기 시간을 확인할 수 있다.
