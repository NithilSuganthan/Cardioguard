#!/usr/bin/env bash
# Reproduces all experiments, tables and figures (about 30-40 min on one CPU core).
set -euo pipefail
cd "$(dirname "$0")/src"
BUDGET=100000 python run.py HF 10          # heart failure, 10 x 5-fold nested CV
BUDGET=100000 python run.py UCI 10         # UCI, 10 x 5-fold nested CV
BUDGET=100000 python run.py FRAM 3         # Framingham, 3 x 5-fold nested CV
BUDGET=100000 python run.py UCI 1 loso     # leave-one-hospital-out
python analyze.py HF
python analyze.py UCI
python analyze.py FRAM
python analyze.py LOSO
python stability.py HF 30
python stability.py UCI 30
python stability.py FRAM 30
python stability_analyze.py
for d in HF UCI; do python paired_tests.py $d 2000; done
python paired_tests.py FRAM 1000
python paired_holm.py
python figs.py                             # figures 2-4 and explanation outputs
