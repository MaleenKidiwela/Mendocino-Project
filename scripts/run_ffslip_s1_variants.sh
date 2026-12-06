#!/bin/bash
# 2026-12-03: S1 production (central tau 300, all taus exported) + sensitivity variants (S1 output review M5).
# <= 7 processes: main with a 4-process far-station pool, 3 variants at a time with 1 process each.
cd /home/seismic/LFE
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home/seismic/anaconda3/envs/lfe/bin/python
nice -n 10 $PY scripts/sci_ffslip_s1_velocities.py --procs 4 > logs/ffslip_s1.log 2>&1 &
printf '%s\n' "--cme west" "--cme all" "--small-steps free" "--small-steps none" "--amp-free" "--shift6" "--seasonal-epoch" |
  xargs -P 3 -I{} sh -c 'nice -n 10 '$PY' scripts/sci_ffslip_s1_velocities.py --procs 1 {} > "logs/ffslip_s1_variant_$(echo {} | tr -d " -").log" 2>&1'
wait
echo all done
