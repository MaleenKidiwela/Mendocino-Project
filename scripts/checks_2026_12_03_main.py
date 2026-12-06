#!/usr/bin/env python
"""Quick checks by the main session, 2026-12-03. Usage: python scripts/checks_2026_12_03_main.py <check>"""
import sys
import pandas as pd

R0 = '/home/seismic/LFE'


def s3_loo_rows():
    """which rows of s3_fits.csv are leave-out runs (for the figure's leave-one-out range)"""
    F = pd.read_csv(f'{R0}/data/sci/ferndale_slip/s3_fits.csv')
    q = F[F['drop'] != 'none']
    print(q[['span', 'tau', 'rho', 'radius', 'drop', 'swarm', 'coverage', 'q2014', 'nsta', 'dphi_NS']].to_string())


if __name__ == '__main__':
    globals()[sys.argv[1]]()
