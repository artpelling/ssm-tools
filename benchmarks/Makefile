# Two presets with separate outputs:
#   make sanity   tiny quick checks (minutes on a laptop), output in generated/sanity/
#   make results  full sweep, ONLY for the benchmark machine (40 cores, 120 GB), output in generated/
RUN_SOURCES := src/sweep.py src/run.py src/methods.py src/data.py src/cost_model.py src/utils.py

FULL_DATA_DIR := generated/data
FULL_STAMP := $(FULL_DATA_DIR)/runs/.complete
FULL_SUMMARY := $(FULL_DATA_DIR)/summary.csv $(FULL_DATA_DIR)/sv-errors.npz
FULL_FIGURES := $(addprefix generated/figures/,runtime.pdf memory.pdf ir-error.pdf sv-error.pdf)

SANITY_DATA_DIR := generated/sanity/data
SANITY_STAMP := $(SANITY_DATA_DIR)/runs/.complete
SANITY_SUMMARY := $(SANITY_DATA_DIR)/summary.csv $(SANITY_DATA_DIR)/sv-errors.npz
SANITY_FIGURES := $(addprefix generated/sanity/figures/,runtime.pdf memory.pdf ir-error.pdf sv-error.pdf)

# additional arguments of compute-benchmarks and plan-benchmarks, e.g.
# make results SWEEP_ARGS="--datasets miracle --scenarios D1 --methods gram lanczos"
# make sanity SWEEP_ARGS="--h5 /path/to/MIRACLE/provider/D1.h5"
SWEEP_ARGS ?=
.PHONY: sanity results figures plan clean distclean

sanity: $(SANITY_FIGURES)

results: $(FULL_SUMMARY)

figures: $(FULL_FIGURES)

plan:
	uv run plan-benchmarks --preset full $(SWEEP_ARGS)

$(SANITY_STAMP): $(RUN_SOURCES)
	uv run compute-benchmarks --preset sanity $(SWEEP_ARGS)

$(SANITY_SUMMARY) &: $(SANITY_STAMP) src/summary.py
	uv run compute-summary --preset sanity

$(SANITY_FIGURES) &: $(SANITY_SUMMARY) src/figures.py src/plotting.py
	uv run figures --preset sanity --no-show

$(FULL_STAMP): $(RUN_SOURCES)
	uv run compute-benchmarks --preset full $(SWEEP_ARGS)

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
