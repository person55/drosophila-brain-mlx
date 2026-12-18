PYTHON ?= .venv/bin/python
PORT ?= 8765
TASK ?= outputs/dev/task.md
EXP02_OUT ?= outputs/exp02
RESTORE_OUT ?= outputs/exp02r
EXP03_OUT ?= outputs/exp03
EXP04_OUT ?= outputs/exp04
BODY_PYTHON ?= outputs/dev/fly-env/bin/python

.PHONY: help prepare serve check python-check web-check verify verify-all develop backend visualization review research graph backup atlas verify-atlas exp02 verify-exp02 exp02r verify-exp02r exp03 verify-exp03
help:
	@echo "Closed loop: make exp04 EXP04_OUT=outputs/new-run | verify-exp04 | replay-body"
	@echo "Balance and sensory tests: make exp03 EXP03_OUT=outputs/new-run | verify-exp03"
	@echo "make prepare | atlas | serve | -j2 check | verify | verify-all | verify-atlas | exp02 EXP02_OUT=outputs/new-run | verify-exp02 | graph | backup"
	@echo "Model calls with TASK=path.md: make -j2 develop | review | research"
	@echo "Restoration: make exp02r RESTORE_OUT=outputs/new-run | verify-exp02r"

# Only compile missing packs. Verify the raw input before producing any pack.
prepare:
	@mkdir -p outputs/dev/logs
	bash tools/fetch_upstream.sh > outputs/dev/logs/fetch.log
	@test "$$(grep -c ': OK$$' outputs/dev/logs/fetch.log)" = 8 || { cat outputs/dev/logs/fetch.log; exit 1; }
	@test -f data/pack/v630/manifest.json || $(PYTHON) -m lif.compile_pack
	$(PYTHON) -m lif.verify_pack
	@set -e; for seed in 0 1 2 3 4; do \
		test -f data/pack/v630-shuffled-seed$$seed/manifest.json || \
		$(PYTHON) -m lif.shuffle_pack --pack data/pack/v630 --seed $$seed; \
	done

serve:
	$(PYTHON) -m lif.web_api --port $(PORT)

exp02:
	@test -s outputs/3d/atlas/atlas.json || { echo "Run make atlas first"; exit 1; }
	@test ! -e "$(EXP02_OUT)" || { echo "Choose an unused EXP02_OUT directory"; exit 1; }
	$(PYTHON) tools/exp02.py all --out "$(EXP02_OUT)"

outputs/dev/bin/exp02r.dylib: tools/exp02r_cpu.cpp
	@mkdir -p outputs/dev/bin
	clang++ -O3 -std=c++17 -fno-fast-math -ffp-contract=off -mcpu=native -dynamiclib $< -o $@

exp02r: outputs/dev/bin/exp02r.dylib
	@test ! -e "$(RESTORE_OUT)" || { echo "Choose an unused RESTORE_OUT directory"; exit 1; }
	$(PYTHON) tools/exp02r_plan.py "$(RESTORE_OUT)"
	$(PYTHON) tools/exp02r_run.py "$(RESTORE_OUT)"
	$(PYTHON) tools/exp02r_metal.py "$(RESTORE_OUT)"
	$(PYTHON) tools/exp02r_focus.py "$(RESTORE_OUT)"
	$(PYTHON) tools/exp02r_metal.py "$(RESTORE_OUT)" --focus
	$(PYTHON) tools/exp02r_report.py "$(RESTORE_OUT)"
	$(PYTHON) tools/verify_exp02r.py --root "$(RESTORE_OUT)" --port 0 --export --full

verify-exp02r:
	$(PYTHON) tools/verify_exp02r.py --root "$(RESTORE_OUT)" --port $(PORT) --full

exp03: outputs/dev/bin/exp02r.dylib
	@mkdir "$(EXP03_OUT)"
	@shasum -a 256 -c outputs/dev/qa/exp03/plan.sha256
	@set -e; $(PYTHON) tools/exp03_balance.py "$(EXP03_OUT)" & pid=$$!; \
		$(PYTHON) tools/exp03_sense.py "$(EXP03_OUT)" || { wait $$pid; exit 1; }; wait $$pid
	$(PYTHON) -u tools/exp03_metal.py "$(EXP03_OUT)" > "$(EXP03_OUT)/crosscheck.log"
	$(PYTHON) tools/exp03_report.py "$(EXP03_OUT)"
	$(PYTHON) tools/exp03_timing.py "$(EXP03_OUT)"
	$(PYTHON) tools/verify_exp03.py "$(EXP03_OUT)"

verify-exp03:
	$(PYTHON) tools/verify_exp03.py "$(EXP03_OUT)" --port $(PORT)

.PHONY: exp04 verify-exp04 replay-body
exp04:
	@test ! -e "$(EXP04_OUT)" || { echo "Choose an unused EXP04_OUT directory"; exit 1; }
	PYTHONPATH=src $(BODY_PYTHON) tools/exp04.py "$(EXP04_OUT)"
	PYTHONPATH=src $(BODY_PYTHON) tools/verify_exp04.py "$(EXP04_OUT)"

verify-exp04:
	$(PYTHON) tools/verify_exp04.py "$(EXP04_OUT)" --port $(PORT)

replay-body:
	$(BODY_PYTHON) tools/exp04_pc.py --mode all

atlas:
	$(PYTHON) tools/fetch_atlas.py
	outputs/3d/env/bin/python tools/build_atlas.py

verify-atlas:
	$(PYTHON) tools/verify_atlas.py --port $(PORT)

verify-exp02:
	$(PYTHON) tools/verify_exp02.py --port $(PORT) --root "$(EXP02_OUT)"

check: python-check web-check
python-check:
	$(PYTHON) -m pytest
web-check:
	@test -s web/index.html
	@set -e; for script in web/*.js; do node --check "$$script"; done

# These targets expect a running local server and the saved EXP-01 baseline.
verify:
	$(PYTHON) tools/verify_web.py --port $(PORT)
verify-all:
	$(PYTHON) tools/verify_web.py --port $(PORT) --all

graph:
	outputs/dev/graph/bin/graphify update .

backup:
	$(PYTHON) tools/backup_project.py

# Model calls are explicit. No agent is launched by prepare, serve or check.
develop: backend visualization
backend visualization review research:
	@bash tools/agent.sh $@ "$(TASK)"
