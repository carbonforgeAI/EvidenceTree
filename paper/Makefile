PYTHON ?= $(abspath ../.venv/bin/python)
LATEXMK ?= latexmk
CAUSAL_AUDIT_RENDERER := render_causalgame_audit.py
CAUSAL_AUDIT_TEX := tables/causalgame_audit_metrics.tex
CAUSAL_BUNDLE ?= data/causalgame/complete-18pair-v1
CAUSAL_BUNDLE_VERIFIER := ../benchmarks/causalgame/verify_complete_campaign_bundle.py
LSS_INTERLEAVED_RENDERER := render_llmservingsim_interleaved.py
LSS_INTERLEAVED_TEX := tables/llmservingsim_interleaved_pending.tex
LSS_INTERLEAVED_JSON := data/llmservingsim/interleaved-comparison-summary.json
# The scored two-turn campaign is bundled; the detached digests below are
# the ones recorded in data/llmservingsim/interleaved-comparison-summary.json.
LSS_TWO_TURN := data/llmservingsim/two-turn
LSS_TWO_TURN_PRECOMMIT ?= $(LSS_TWO_TURN)-precommit.json
LSS_TWO_TURN_PRECOMMIT_SHA256 ?= 27751a5cc5e843566fb505abe592f779fa6ca93207cc80e404935643e117852f
LSS_TWO_TURN_SCIENTIST_RECEIPT ?= $(LSS_TWO_TURN)-launch-receipt.json
LSS_TWO_TURN_SCIENTIST_RECEIPT_SHA256 ?= a659ff00ce7cb70ba7566abaf906da26a8ef88519181a62d7b300d7d20b30495
LSS_TWO_TURN_EVALUATION_RECEIPT ?= $(LSS_TWO_TURN)-evaluation-launch-receipt.json
LSS_TWO_TURN_EVALUATION_RECEIPT_SHA256 ?= 2a25960bda207857bfaee5c25913666d2c6fbb40c703c639742bad47921153fd
LSS_TWO_TURN_CAMPAIGN_AUDIT ?= $(LSS_TWO_TURN)-campaign-audit.json
LSS_TWO_TURN_CAMPAIGN_AUDIT_SHA256 ?= cc908105b044b1ef60436dbb72080e5d5e405da5b49c0b7f4d2a4202b761563b
LSS_TWO_TURN_SCORE ?= $(LSS_TWO_TURN)-score.json
LSS_TWO_TURN_SCORE_SHA256 ?= f80029c897535502447b7abea96d62d29db2ee2b9442a471e155d0907a9e454c
HPO_RENDERER := render_hpo_results.py
HPO_TEX := tables/hpo_metrics.tex
HPO_RUNS := ../examples/hpo_mlp/runs
HPO_WORKERS ?= 6
AUDIT_WORKERS ?= 8
# Generated manuscript inputs that `make verify` regenerates and compares with Git.
GENERATED_INPUTS := $(CAUSAL_AUDIT_TEX) $(HPO_TEX) $(LSS_INTERLEAVED_TEX) \
  $(LSS_INTERLEAVED_JSON) data/uci_model_validation_trace_v5.json

.PHONY: all figures causalgame-audit hpo-results paper llmservingsim-two-turn-results uci-replay uci-trace verify synthetic-audit hpo-sweep inspect clean hpo-figures

all: figures causalgame-audit hpo-results llmservingsim-two-turn-results paper

# Regenerate every manuscript input from the frozen records and fail if any differs.
verify: uci-trace causalgame-audit hpo-results llmservingsim-two-turn-results
	cd .. && $(PYTHON) -m pytest -q tests/test_restart_policy_audit.py paper/tests
	cd .. && git diff --exit-code -- $(addprefix paper/,$(GENERATED_INPUTS))

# Strictly replay the bundled UCI ledger; the trace records this replay as verified.
uci-replay:
	cd .. && $(PYTHON) -m evidence_tree.cli verify paper/data/uci-concrete

uci-trace: uci-replay
	cd .. && $(PYTHON) paper/data/freeze_uci_trace_v5.py

# Rerun the 5,000-seed all-null audit (minutes on a laptop CPU).
synthetic-audit:
	cd .. && $(PYTHON) scripts/restart_policy_audit.py --seeds 5000 \
	  --workers $(AUDIT_WORKERS) --output paper/data/restart_policy_audit.json
	cd .. && $(PYTHON) -m pytest -q tests/test_restart_policy_audit.py

# Rerun the live Iris sweep and oracle (hours of CPU), then compare the
# regenerated report with the printed macros and redraw the HPO figures.
hpo-sweep:
	cd .. && $(PYTHON) examples/hpo_mlp/fetch.py
	cd .. && $(PYTHON) examples/hpo_mlp/sweep.py --datasets iris --seeds 150 \
	  --traced 3 --workers $(HPO_WORKERS) --logdir examples/hpo_mlp/runs/full-iris
	cd .. && $(PYTHON) examples/hpo_mlp/oracle.py --dataset iris --seeds 500 \
	  --workers $(HPO_WORKERS)
	cd .. && $(PYTHON) examples/hpo_mlp/report.py --logdir examples/hpo_mlp/runs/full-iris
	cd .. && $(PYTHON) examples/hpo_mlp/report.py --min-seed 11 \
	  --logdir examples/hpo_mlp/runs/full-iris \
	  --output examples/hpo_mlp/runs/full-iris/hpo_report_seeds11-150.json
	mkdir -p build
	$(PYTHON) $(HPO_RENDERER) --allow-unpinned \
	  --iris $(HPO_RUNS)/full-iris/hpo_report.json \
	  --iris-unpreviewed $(HPO_RUNS)/full-iris/hpo_report_seeds11-150.json \
	  --output build/hpo_metrics_regenerated.tex
	$(MAKE) hpo-figures
	diff -I '^\\newcommand{\\HPOIrisCommit}' $(HPO_TEX) build/hpo_metrics_regenerated.tex

# Needs the gitignored sweep artifacts under examples/hpo_mlp/runs (not part of all).
hpo-figures:
	mkdir -p figures/generated build/matplotlib
	MPLCONFIGDIR=build/matplotlib MPLBACKEND=Agg $(PYTHON) figures/make_hpo.py

figures:
	mkdir -p figures/generated build/rendered build/matplotlib
	MPLCONFIGDIR=build/matplotlib MPLBACKEND=Agg $(PYTHON) figures/make_pipeline.py
	MPLCONFIGDIR=build/matplotlib MPLBACKEND=Agg $(PYTHON) figures/check_pipeline_layout.py
	MPLCONFIGDIR=build/matplotlib MPLBACKEND=Agg $(PYTHON) figures/make_architecture.py

causalgame-audit:
	$(PYTHON) $(CAUSAL_BUNDLE_VERIFIER) $(CAUSAL_BUNDLE)
	$(PYTHON) $(CAUSAL_AUDIT_RENDERER) --bundle $(CAUSAL_BUNDLE) --output $(CAUSAL_AUDIT_TEX)

hpo-results:
	$(PYTHON) $(HPO_RENDERER) --output $(HPO_TEX)

paper:
	mkdir -p build
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex

llmservingsim-two-turn-results:
	@test -n "$(LSS_TWO_TURN_PRECOMMIT_SHA256)" \
	  -a -n "$(LSS_TWO_TURN_SCIENTIST_RECEIPT_SHA256)" \
	  -a -n "$(LSS_TWO_TURN_EVALUATION_RECEIPT_SHA256)" \
	  -a -n "$(LSS_TWO_TURN_CAMPAIGN_AUDIT)" \
	  -a -n "$(LSS_TWO_TURN_CAMPAIGN_AUDIT_SHA256)" \
	  -a -n "$(LSS_TWO_TURN_SCORE)" -a -n "$(LSS_TWO_TURN_SCORE_SHA256)" || \
	  (echo "the complete two-turn fallback chain and detached digests are required" >&2; exit 2)
	PYTHONPATH=..:../src $(PYTHON) $(LSS_INTERLEAVED_RENDERER) \
	  --precommit "$(LSS_TWO_TURN_PRECOMMIT)" \
	  --precommit-sha256 "$(LSS_TWO_TURN_PRECOMMIT_SHA256)" \
	  --scientist-launch-receipt "$(LSS_TWO_TURN_SCIENTIST_RECEIPT)" \
	  --scientist-launch-receipt-sha256 "$(LSS_TWO_TURN_SCIENTIST_RECEIPT_SHA256)" \
	  --evaluation-launch-receipt "$(LSS_TWO_TURN_EVALUATION_RECEIPT)" \
	  --evaluation-launch-receipt-sha256 "$(LSS_TWO_TURN_EVALUATION_RECEIPT_SHA256)" \
	  --campaign-audit "$(LSS_TWO_TURN_CAMPAIGN_AUDIT)" \
	  --campaign-audit-sha256 "$(LSS_TWO_TURN_CAMPAIGN_AUDIT_SHA256)" \
	  --score "$(LSS_TWO_TURN_SCORE)" \
	  --score-sha256 "$(LSS_TWO_TURN_SCORE_SHA256)" \
	  --output-json "$(LSS_INTERLEAVED_JSON)" \
	  --output-tex "$(LSS_INTERLEAVED_TEX)"

inspect: all
	pdftoppm -png -r 150 build/main.pdf build/rendered/page
	pdfinfo build/main.pdf | grep -E 'Pages|Page size'

# Keep the tracked figure PDFs: the HPO panels can only be redrawn from a multi-hour sweep.
clean:
	$(LATEXMK) -C -outdir=build main.tex
	rm -rf figures/generated/*.png build/rendered/*.png
