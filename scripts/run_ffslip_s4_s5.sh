#!/bin/bash
# 2026-12-03: S4 (all stages) then S5 (synthetic + real) production runs, niced, single-threaded BLAS, <= 6 processes.
cd /home/seismic/LFE
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home/seismic/anaconda3/envs/lfe/bin/python
nice -n 10 $PY scripts/sci_ffslip_s4_calibration.py --stage all --procs 6 > logs/ffslip_s4.log 2>&1; echo "S4 exit $?"
nice -n 10 $PY scripts/sci_ffslip_s5_history.py --stage all --procs 6 --nreal 200 > logs/ffslip_s5.log 2>&1; echo "S5 exit $?"
