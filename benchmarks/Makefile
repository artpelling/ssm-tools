# Presets:
#   make sanity        tiny quick checks (minutes on a laptop), output in generated/sanity/
#   make results       full sweep, ONLY for the benchmark machine (40 cores, 120 GB), output in generated/
#   make results-sra1  SRIRACHA SRA1 full plane, 12000 samples (256 GB machine), adds to generated/
RUN_SOURCES := src/sweep.py src/run.py src/methods.py src/data.py src/cost_model.py src/utils.py

FULL_DATA_DIR := generated/data
FULL_STAMP := $(FULL_DATA_DIR)/runs/.complete
FULL_SUMMARY := $(FULL_DATA_DIR)/summary.csv $(FULL_DATA_DIR)/sv-errors.npz
FULL_FIGURES := $(addprefix generated/figures/,runtime.pdf memory.pdf ir-error.pdf sv-error.pdf)

SRA1_STAMP := $(FULL_DATA_DIR)/runs/.complete-sra1

SANITY_DATA_DIR := generated/sanity/data
SANITY_STAMP := $(SANITY_DATA_DIR)/runs/.complete
SANITY_SUMMARY := $(SANITY_DATA_DIR)/summary.csv $(SANITY_DATA_DIR)/sv-errors.npz
SANITY_FIGURES := $(addprefix generated/sanity/figures/,runtime.pdf memory.pdf ir-error.pdf sv-error.pdf)

# additional arguments of compute-benchmarks and plan-benchmarks, e.g.
# make results SWEEP_ARGS="--datasets miracle --scenarios D1 --methods gram lanczos"
# make sanity SWEEP_ARGS="--h5 /path/to/MIRACLE/provider/D1.h5"
SWEEP_ARGS ?=
# remote benchmark machine (ssh host) and its benchmarks directory, for `make sync` / `make overview`
BIGBOX ?= bigbox
REMOTE_DIR ?= ~/ssm-tools/benchmarks
.PHONY: sanity results figures plan plan-sra1 results-sra1 sync overview clean distclean

sanity: $(SANITY_FIGURES)

results: $(FULL_SUMMARY)

figures: $(FULL_FIGURES)

plan:
	mkdir -p generated
	uv run plan-benchmarks --preset full $(SWEEP_ARGS) | tee generated/plan.log

plan-sra1:
	mkdir -p generated
	uv run plan-benchmarks --preset sra1 $(SWEEP_ARGS) | tee generated/plan-sra1.log

# SRA1 runs go into the full results directory; summary and figures cover all cases there
results-sra1: $(SRA1_STAMP)
	uv run compute-summary --preset full
	uv run figures --preset full --no-show

# copy the results of the benchmark machine (incremental, never deletes local files)
sync:
	mkdir -p $(FULL_DATA_DIR)/runs
	rsync -az --info=stats1 $(BIGBOX):$(REMOTE_DIR)/$(FULL_DATA_DIR)/runs/ $(FULL_DATA_DIR)/runs/
	rsync -az --ignore-missing-args $(BIGBOX):$(REMOTE_DIR)/plan.log generated/plan.log
	rsync -az --ignore-missing-args $(BIGBOX):$(REMOTE_DIR)/generated/plan.log generated/plan.log
	rsync -az --ignore-missing-args $(BIGBOX):$(REMOTE_DIR)/generated/plan-sra1.log generated/plan-sra1.log

# live overview of the full sweep (incl. sra1, using generated/plan*.log): generated/figures/overview.{pdf,png}
overview: sync
	uv run overview --preset full --no-show

$(SANITY_STAMP): $(RUN_SOURCES)
	uv run compute-benchmarks --preset sanity $(SWEEP_ARGS)

$(SANITY_SUMMARY) &: $(SANITY_STAMP) src/summary.py
	uv run compute-summary --preset sanity

$(SANITY_FIGURES) &: $(SANITY_SUMMARY) src/figures.py src/plotting.py
	uv run figures --preset sanity --no-show

$(FULL_STAMP): $(RUN_SOURCES)
	uv run compute-benchmarks --preset full $(SWEEP_ARGS)

$(SRA1_STAMP): $(RUN_SOURCES)
	uv run compute-benchmarks --preset sra1 $(SWEEP_ARGS)

$(FULL_SUMMARY) &: $(FULL_STAMP) src/summary.py
	uv run compute-summary --preset full

$(FULL_FIGURES) &: $(FULL_SUMMARY) src/figures.py src/plotting.py
	uv run figures --preset full --no-show

# keeps the (expensive) full run results
clean:
	rm -f $(FULL_SUMMARY) $(FULL_FIGURES)
	rm -rf generated/sanity

distclean:
	rm -rf generated
