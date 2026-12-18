# FlyWire 3D · 구현 계약

[기존 API](WEB_API.md)

## 화면 사용법과 검증 기록

2026-12-17 · [맥미니에서 열기](http://127.0.0.1:8765/) · [실험 기록](EXP-01.md) · [학습 해석](LEARNING.md)

- **해부학**에서 드래그로 회전하고 휠로 확대한다. 화면 아래에서 뇌와 전신을 바꾼다. 오른쪽 위 레이어 메뉴에서는 외곽, 영역, 뉴런 골격과 몸체를 각각 켜거나 끌 수 있다. / 키로 이름 또는 ID를 검색하고 0 키로 시점을 복원한다.
- **영역**에서 78개 참조 영역의 색을 구분하고 목록이나 직접 선택으로 하나를 강조한다. 좌우 한 쌍은 같은 색을 쓴다. 영역의 색은 발화량과 무관하다.
- **출력 차단**은 전기생리에서 선택한 뉴런의 출력만 막고 같은 조건의 1초 대조 시행과 총 발화 및 MN9을 비교한다. [판별 실험](EXP-02.md)은 별도로 저장한 192 ms의 순서·간격·방해 과제와 내부 가중치 조정·복원을 다룬다.
- **전기생리**에서 원본 100 Hz·시드 0을 재생해 본다. MN9을 누르면 가지와 100 ms 구간의 막전위 근삿값이 보인다. 첫 발화 35.9 ms는 36.0 ms 눈금에 포함된다. 뉴런의 과거 발화는 30 ms 동안 서서히 어두워진다. 파랑은 음의 가중치를 가진 뉴런이 발화한 경우다. 상대 뉴런이 억제됐다는 판정은 별도 대조 실험이 필요하다.
- **학습**에서 CB0434를 검색하고 A의 16회와 80회, B의 80회를 비교한다. 같은 뉴런의 계수가 +0.02030, −0.05417, +0.04312로 달라진다. 선택해도 음수의 가지는 어둡게 유지한다. 과제별 전체 단계의 절댓값 98백분위를 표시 상한으로 사용하므로 정량 비교는 숫자를 확인한다.
- 브라우저는 Three.js 0.160.1을 로컬로 불러온다. WebGL2를 사용할 수 없으면 같은 좌표를 Canvas 2D에 투영해 표시한다. 기본 검증은 WebGL2에서 수행했다.

### 데이터와 한계

- [FlyWire Codex 630](https://storage.googleapis.com/flywire-data/codex/data/fafb/630/coordinates.csv.gz)에서 각 ID의 첫 좌표를 대표점으로 썼다. 모델 ID 127,400개 전부 대응한다. [v630 골격의 원본 형식](https://github.com/navis-org/fafbseg-py/blob/b62bed6572afb98ac6e64e738b8805341e7ee027/fafbseg/flywire/skeletonize.py)을 읽고 짧은 말단을 줄인 뒤 기존 조상과 분기점을 따라 선을 단순화했다. 말단 기준은 최대 3.6 μm, 단일 가지의 표본 간격 기준은 5 μm다. 918,139개 선분은 접촉 위치와 실제 신경돌기의 굵기를 뜻하지 않는다.
- 골격 1,352개는 EXP-01 270회에서 발화한 840개와 좌우에서 층화 표집한 배경 512개다. 후자는 반구마다 optic 140개, central 64개, visual_projection 40개, visual_centrifugal 12개를 시드 630으로 골랐다. 관심 회로가 집중된 곳의 선 밀도를 뇌 전체의 세포 밀도로 읽을 수 없다.
- [뇌 외곽](https://github.com/navis-org/navis-flybrains/tree/1c38ba6420449f6ab879c18f2a44bdc75548cc28/flybrains/meshes) 삼각형 98,402개와 [FlyWire에 정합한 JFRC2NP](https://github.com/navis-org/fafbseg-py/tree/b62bed6572afb98ac6e64e738b8805341e7ee027/fafbseg/data) 영역 표면 78개를 사용했다. 영역 경계는 참조 템플릿에서 왔다.
- [NeuroMechFly / FlyGym v1.2.1](https://github.com/NeLy-EPFL/flygym/tree/v1.2.1) 전신은 해당 릴리스의 관절 자세와 메시 69개를 조립하고 면 수를 줄였다. 머리 중심을 뇌 중심에 맞춰 전신을 1.15배로 표시했다. 같은 표본의 정확한 해부학적 정합이나 운동 예측 용도로 쓸 수 없다. 자료는 연구용 맥과 그 로컬 백업 안에 둔다. 인용과 재사용은 [FlyWire 안내](https://flywire.ai/guidelines), 각 원본 저장소와 동봉한 라이선스를 확인한다.

### 재생성

로컬 EXP-01의 Parquet 9개, readout/weights.csv, v630과 재배선 5개 팩이 필요하다. 전체 백업에서 복구한 경우에는 구성해 둔 atlas 파일을 바로 사용한다. 재생성이 필요할 때 저장소 루트에서 실행한다.

```sh
uv venv --python .venv/bin/python outputs/3d/env
uv pip install --python outputs/3d/env/bin/python -r tools/requirements-atlas.txt
make atlas
make serve
# 별도 터미널
make verify-atlas
```

`tools/fetch_atlas.py`는 기존 원자료를 재사용하고 누락분을 내려받는다. `outputs/3d/research/sources.txt`에 원자료 1,401개의 SHA-256, 이름과 URL을 남긴다. `tools/build_atlas.py`는 표시 자료 6개를 `outputs/3d/atlas/`에 만든다. 재생성 전 기존 해시를 따로 보존한다. 이번 재생성에서 이진 파일 5개는 모두 이전과 동일했다.

### 검증

- Python 332개 통과, 별도 MaleCNS 이름 팩이 필요한 1개 제외. 206개 API 검사와 추가 빈도 90회 대조가 통과했다. 원본·재배선 0·무자극의 시드 0에서 전압 계산의 역치 초과 여부를 454개 뉴런 기록의 4,540,000틱에서 발화 이벤트와 대조했다. 차이는 없었다.
- 재배선 0에서 표시한 뉴런끼리의 연결만 보면 기타 뉴런 43개의 출력 부호를 확인할 수 없었다. 전체 연결을 쓰면 미확인 0개다. 여섯 팩 모두 뉴런 순서와 전체 출력 부호가 같다. 서버의 팩 해시와 화면의 ID를 확인한 뒤 표시한다.
- 학습 A·B 각각의 최종 계수 411개는 원래 표와 절대 오차 0이었다. 브라우저에서 두 과제의 다섯 단계와 음수 뉴런 선택을 확인했다. 1440 × 900, 390 × 844 화면에서 모드 전환과 확대, 선택을 확인했다. 회전 전후 선택 ID와 집계가 일치했다.
- 증거는 `outputs/dev/qa/`의 `test-3d-final.txt`, `verify3d.txt`, `rates3d.txt`, `atlas-check.txt`, `trace-3d.txt`, `score-3d.txt`, `v3-final.json`과 화면 캡처에 보관한다.

## 데이터

- `/api/run` 기존 형식 유지. `lif` 필드는 {rest,threshold,decayV,decayG,v0Term,coupleG,wSyn,wExt,delayTicks,refractoryTicks}다. 기록된 발화와 연결로 선택 뉴런의 막전위를 근사 재구성할 수 있다. 이 경우 근사임을 표시한다.
- `/api/learning`은 {steps:[16,32,48,64,80],ids:["…",…],mean:[…],std:[…],A:[[weights…],…],B:[[weights…],…]}다. 특성 411개와 훈련 80회의 표준화를 고정하고 각 자극 빈도마다 시드 0부터 4·8·12·16·20개씩 늘려 릿지 회귀로 다시 적합한다. A는 150·200 Hz 대 50·100 Hz, B는 100·150 Hz 대 50·200 Hz다. 각 배열은 양수 분류가 앞의 조건이다. 내부 연결은 불변이다. 양수 계수는 블룸, 음수는 감광, 0은 중립이다.
- `/atlas/atlas.json`은 {ids:string[], cells:{[id]:{name:string,nt:string}}, regions:[{name,start,count}], body:[{name,start,count}], fibers:[{id,start,count}],...}이다. ids는 전체 127400개 뉴런 순서다. cells는 주로 골격 표본의 짧은 이름과 예측 전달물질이다. 없거나 빈 경우도 있다.
- 모든 .bin은 little-endian Float32 xyz triples. 단위 μm, 뇌 중심이 (0,0,0) 근처다. +x 화면 오른쪽, +y 위, +z 관찰자 쪽이다. 정면에서 뇌 전체 너비 약 840, 높이 약 410, 깊이 약 280이다. `/atlas/brain.bin` 뇌 외곽, `regions.bin` 영역들, `body.bin` 전신은 인덱스 없는 삼각형 모음이다. 몸체는 머리를 뇌에 근사 정렬한 별도 NeuroMechFly 표본이다. 꼬리는 -z 방향, 몸체 모드에서는 비스듬히 옆으로 기본 회전하고 전신에 맞춰 축소한다.
- `/atlas/points.bin`은 ids 순서의 참조점 한 개씩 (세포체가 아님). `/atlas/fibers.bin`은 가지 선분 쌍(line segments)이다. start, count는 모두 vertex 단위다. 예를 들면 fibers[k]의 선분은 float 배열에서 start*3부터 (start+count)*3 직전까지다. 수록하지 않은 골격은 대표점으로 표시한다. 구체적 시냅스 접촉 위치나 가지 안 전도는 표시하지 않는다.
- 관리자가 `web/three.module.js`로 로컬 Three.js r160 단일 모듈을 공급한다. 정적 자산은 web/ 바로 아래다. 외부 네트워크, 인라인 스크립트 금지.

## 화면과 렌더러 사이의 계약

UI 담당자가 index.html, style.css, app.js와 fly.svg를 담당한다. 렌더러 담당자는 viewer.js를 담당한다. app.js는 ES 모듈이다. UI에서 아래를 사용한다.

```js
import { createViewer } from './viewer.js'
const viewer = await createViewer(canvas, {onSelect(id) {}, onHover(id, x, y) {}, onViewChange(zoom) {}})
// id string, null means clear. x,y in viewport client CSS px. zoom as scale factor, fit=1.
viewer.hasId(id) // check a string ID against this atlas
viewer.atlas // parsed atlas.json, ready at return
viewer.setRun(run) // raw /api/run data
viewer.setMode("anatomy") // or "activity" or "learning"
viewer.setLayers({body:false, shell:true, regions:true, fibers:true}) // full set
viewer.setLearning(learning, "A", 4) // raw /api/learning and 0-based step index (0..4), or B
viewer.seek(10000) // elapsed ticks [0..10000], newest spike time < tick; called often on playback
viewer.select(id) // id or null, UI selects and highlights. No callbacks caused by programmatic select
viewer.zoomBy(1.25)
viewer.reset()
viewer.focus(id) // bring selected neuron into view
```

- UI는 캔버스 크기와 위치를 CSS로 결정한다. 렌더러가 ResizeObserver, 마우스·터치 회전/줌, 클릭 선별을 처리한다. 선택 가능한 후보는 해부학에서 골격을 제공하는 뉴런, 전기생리에서 run.nodes, 학습에서 learning.ids. 배경 전체 좌표는 문맥 정보다.
- 해부학이 첫 화면이다. 검은 바탕과 흰 글자, 흰 선의 간결한 도구 모음. 실물 뇌 형태가 화면 중앙을 크게 채우게 한다. 뇌를 가리는 패널은 피한다. 해부학은 무채색 또는 은빛, 선택은 흰색으로 강하게. 전기생리는 발화하는 당 수용 뉴런을 노랑 #ffdc00, 그 외 양의 출력을 빨강 #ff3434, 음의 출력을 파랑 #2878ff, MN9을 초록 #22ff69로 표시한다. 부호는 atlas.signs에서 전체 출력 연결 기준으로 읽는다. 근거가 없거나 혼합이면 흰색이다. atlas.packHashes는 대조한 6개 팩의 해시 목록이다. 양·음의 출력은 특정 뉴런의 실제 억제를 입증하지 않는다. 학습은 출력 계수가 양수일 때 백색 블룸, 음수일 때 감광이다.
- 처음 열 때 해부학, 원본 100 Hz 시드 0, 전체 시간 10000틱이다. 전기생리 모드에서 원본·재배선·무자극, 시드와 자극 빈도, 재생, 속도와 시간 탐색을 지원한다. 학습은 별도의 실험 기록을 사용하고 자극 설정과 분리한다. 화면에서 세 가지 모드의 의미와 한계를 명확히 전달한다.
