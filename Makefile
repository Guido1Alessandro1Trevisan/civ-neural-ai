PYTHON ?= $(shell for p in .venv/bin/python python3.12 python3; do \
	if command -v "$$p" >/dev/null 2>&1 && "$$p" -c "import pytest" >/dev/null 2>&1; then echo "$$p"; break; fi; \
done; true)
ifeq ($(strip $(PYTHON)),)
PYTHON := python3
endif
PYTEST ?= $(PYTHON) -m pytest

.PHONY: help install verify test lint zero-torch-check hypotheses-check lab-status queue

help:
	@echo "CivRL ML & Autonomous Lab Targets:"
	@echo "  make install          Install editable package with train/eval/dev extras"
	@echo "  make verify           Fast pre-launch gate (model, RL, eval, harness, zero-torch, hypotheses)"
	@echo "  make test             Run full pytest suite"
	@echo "  make lint             Run ruff lint check on core modules"
	@echo "  make lab-status       Render live lab scoreboard (fc_lab_coord.py render-board)"
	@echo "  make queue            Show durable candidate promotion queue"

install:
	$(PYTHON) -m pip install -e ".[train,eval,dev]"

zero-torch-check:
	$(PYTHON) -c "import sys; sys.modules['torch'] = None; sys.path.insert(0, 'src'); sys.path.insert(0, 'scripts'); \
import fc_common, fc_fleet_catalog, fc_eval, fc_eval_fleet, fc_online_rl, fc_lab_coord, fc_controller_harness, fc_council_runner, fc_director_supervisor, run_arch_factorial_2x2; \
import civ_ai.civ5.eval.stats_ci, civ_ai.civ5.eval.run_manifest; \
print('Zero-torch control plane & eval contract OK')"

hypotheses-check:
	$(PYTHON) -c "import json, pathlib; \
rows = [json.loads(line) for line in pathlib.Path('experiments/hypotheses.jsonl').read_text().splitlines() if line.strip()]; \
assert rows and all(k in r for r in rows for k in ('id', 'kind', 'verdict', 'summary')), 'Invalid hypotheses.jsonl row'; \
cfg = json.loads(pathlib.Path('configs/baseline_arm_d_eval.json').read_text()); \
assert cfg['fairness_invariants']['require_zero_cp_leak'] is True; \
print(f'hypotheses.jsonl OK ({len(rows)} rows) + baseline config OK')"

verify: zero-torch-check hypotheses-check
	$(PYTEST) \
		tests/test_pure_civformer.py \
		tests/test_recurrent_plan.py \
		tests/test_rl_methodology_fixes.py \
		tests/test_rl_learning_fixes.py \
		tests/test_recurrent_bptt_ppo.py \
		tests/test_varlen_entities.py \
		tests/test_fast_gpu_trainer.py \
		tests/test_stats_ci.py \
		tests/test_measurement_and_elo_fixes.py \
		tests/test_run_manifest.py \
		tests/test_eval_speedups.py \
		tests/test_fc_online_rl.py \
		tests/test_fc_arbitration.py \
		tests/test_async_streaming_actors.py \
		tests/test_arch_factorial_2x2.py \
		tests/test_fc_subsystem_invariants.py \
		tests/test_controller_harness.py \
		tests/test_director_supervisor.py \
		tests/test_harness_hardening.py \
		tests/test_learning_integrity_mutations.py \
		tests/test_rl_differential_oracle.py \
		tests/test_rl_production_learner_oracle.py \
		tests/test_fc_on_mode_invariants.py \
		tests/test_path2_action_integrity.py \
		tests/test_threat_map_fow.py \
		tests/test_path2_luxury_fow.py \
		tests/test_track2_cf_search.py \
		tests/test_dagger_bootstrap.py \
		tests/test_continuous_verifier.py \
		tests/test_experiment_ledger_and_reward_audit.py
	$(PYTHON) scripts/fc_learning_integrity_gate.py
	CIV5_SCIENTIFIC_REGISTRY_DB=/tmp/civ5_verify_registry.db $(PYTHON) scripts/fc_continuous_verifier.py --offline-only

test:
	$(PYTEST) tests/

lint:
	$(PYTHON) -m ruff check --select F,E9 src/ scripts/fc_fleet_catalog.py scripts/fc_controller_harness.py scripts/fc_common.py scripts/fc_lab_coord.py scripts/fc_referee_audit.py scripts/fc_civ_investigator.py scripts/run_arch_factorial_2x2.py

lab-status:
	$(PYTHON) scripts/fc_lab_coord.py render-board

queue:
	$(PYTHON) scripts/fc_lab_coord.py queue
