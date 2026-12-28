#!/usr/bin/env bash
# Full weight-space counting pipeline. Run from the repo root with PYTHONPATH/HF_HOME set as in the README.
set -euo pipefail
S=weight_space_counting/scripts
python3.11 $S/check_copy.py             # copy reproduces the hub snapshot
python3.11 $S/read_weights.py           # stage 1: weights only
python3.11 $S/collect.py                # stage 2: teacher-forced captures, train + val
python3.11 $S/measure_components.py     # weight reading vs measured effects
python3.11 $S/program_circuit.py        # stage 3: programmed circuit + controls (val selection, offline)
python3.11 $S/fit_readout.py            # fitted-readout reference
python3.11 $S/evaluate.py --split val   # real decoding, val
python3.11 $S/evaluate.py --split test --save_fixed   # real decoding, test (once)
python3.11 $S/analyze_results.py
python3.11 $S/plot_figures.py
