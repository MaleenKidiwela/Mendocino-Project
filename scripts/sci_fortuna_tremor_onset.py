#!/usr/bin/env python3
"""Fortuna 2014 swarm onset from the matched-filter scans (code review fix 6, 2026-12-03).

Weekly counts of matched-filter detections made by templates AT THE SWARM LOCATION (swarm-scan templates in the fault box
at x 24-34 km, |y| < 6 km; and the near-fault low-FI templates, which are swarm events), deduplicated per +-3 s across
the two scans, by detection strength (ratio = mean CC / threshold), against ComCat events at x 24-34 km, |y| < 6 km.
Record sections (2-8 Hz, all 15 stations, ordered by along-fault x) of the strongest detections between 2014-01-20 and
2014-03-02 for a visual check, with the swarm template's own record section for comparison:
BASE/onset_review/*.png.
Output: data/sci/fortuna2014_tremor/swarm_onset_weekly.csv, swarm_onset_feb_top.csv,
figures/fortuna2014_swarm_onset_mf.png.
Usage: python -I scripts/sci_fortuna_tremor_onset.py
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fortuna_tremor_common as C  # noqa: E402
from sci_fortuna_tremor_mf import dedupe  # noqa: E402


def section(t0, title, fn, pre=20, post=60):
    from scipy.signal import butter, sosfilt
    st = C.station_coords()
    xy, _ = C.fault_frame()
    sx, _ = xy(st.lat.values, st.lon.values)
    day = t0.floor('D')
    a = (t0 - day).total_seconds() - pre
    b = a + pre + post
    fig, ax = plt.subplots(figsize=(7, 6))
    for k, i in enumerate(np.argsort(sx)):
        code = st.index[i]
        d = C.load_day(code, day)
        if not d:
            continue
        ch = next((c for c in d if c[-1] in 'N1'), list(d)[0])
        x, ok = d[ch]
        fs = C.FS[C.KIND[code]]
        y = sosfilt(butter(4, [2, 8], btype='band', fs=fs, output='sos'), x)
        w = y[int(max(a, 0) * fs):int(min(b, 86400) * fs)]
        if len(w) == 0 or np.std(w) == 0:
            continue
        tt = np.arange(len(w)) / fs - pre
        ax.plot(tt, k + 0.45 * w / np.percentile(np.abs(w), 99.5), lw=0.3, color='k')
        ax.text(-pre, k + 0.25, code, fontsize=6, color='b')
    ax.set_title(title, fontsize=8)
    ax.set_xlabel('s after detection (origin) time')
    fig.savefig(fn, dpi=90)
    plt.close(fig)


def main():
    T = pd.read_csv(f'{C.OUT}/mf_swarm_templates.csv', parse_dates=['t'])
    TL = pd.read_csv(f'{C.OUT}/mf_lfe_templates.csv', parse_dates=['t'])
    sw_ids = set(T[(T.group == 'fault_box') & T.x.between(24, 34) & (T.y.abs() < 6)].id)
    lf_ids = set(TL[C.near_fault(TL.x, TL.y, TL.dep)].id)
    S = pd.read_csv(f'{C.OUT}/mf_swarm_detections.csv')
    L = pd.read_csv(f'{C.OUT}/mf_lfe_detections.csv')
    D = pd.concat([S[S.template.isin(sw_ids)].assign(scan='swarm'), L[L.template.isin(lf_ids)].assign(scan='lowFI')],
                  ignore_index=True)
    D['time'] = pd.to_datetime(D.time, format='mixed')
    D = dedupe(D, 3.0)
    cat = C.load_catalog()
    cat = cat[(cat.t >= C.T0) & (cat.t < C.T1) & cat.x.between(24, 34) & (cat.y.abs() < 6)]
    wk = pd.date_range('2013-09-02', '2015-03-02', freq='W-MON')
    def weekly(t, m=None):
        s = pd.Series(1, index=pd.to_datetime(t)) if m is None else pd.Series(1, index=pd.to_datetime(t[m]))
        return s.resample('W-MON', label='left', closed='left').sum().reindex(wk, fill_value=0)
    W = pd.DataFrame({'mf_all': weekly(D.time), 'mf_ratio_ge2': weekly(D.time, D.ratio >= 2),
                      'mf_ratio_ge3': weekly(D.time, D.ratio >= 3), 'comcat': weekly(cat.t)})
    W.index.name = 'week_start'
    W.to_csv(f'{C.OUT}/swarm_onset_weekly.csv')
    C.log('\n' + W['2013-12-30':'2014-03-24'].to_string())
    first = cat[cat.t >= '2013-12-01'].t.min()
    C.log('first ComCat event at the swarm location after 2013-12-01:', first)
    # strongest detections 2014-01-20 .. 03-02 -> record sections
    F = D[(D.time >= '2014-01-20') & (D.time < C.SWARM[0])].nlargest(8, 'ratio').sort_values('time')
    F.to_csv(f'{C.OUT}/swarm_onset_feb_top.csv', index=False)
    od = f'{C.BASE}/onset_review'
    os.makedirs(od, exist_ok=True)
    for r in F.itertuples():
        section(r.time, f'{r.time} MF det. template {r.template} meancc {r.meancc:.2f} ratio {r.ratio:.1f} M {r.mag:.1f}',
                f'{od}/{r.time:%Y%m%dT%H%M%S}.png')
    tm = T[T.id.isin(sw_ids)].nlargest(1, 'mag').iloc[0]
    section(tm.t, f'template {tm.id} (catalogued swarm event) M {tm.mag}', f'{od}/template_{tm.id}.png')
    # figure
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    ax[0].bar(W.index, W.mf_all, width=6, color='0.6', label='matched-filter detections (swarm-location templates, all)')
    ax[0].bar(W.index, W.mf_ratio_ge3, width=6, color='#6a3d9a', label='... with mean CC >= 3 x threshold')
    ax[0].axvline(C.SWARM[0], color='k', ls='--', lw=1)
    ax[0].axvline(C.PRESWARM, color='r', ls=':', lw=1.2)
    ax[0].axvline(C.M68, color='r', ls='--', lw=0.8)
    ax[0].text(C.SWARM[0], ax[0].get_ylim()[1] * 0.92, ' first catalogued swarm event (2 Mar 2014)', fontsize=8)
    ax[0].text(C.PRESWARM, ax[0].get_ylim()[1] * 0.80, ' rise of detections (27 Jan 2014) ', fontsize=8, color='r', ha='right')
    ax[0].set_ylabel('per week')
    ax[0].legend(fontsize=8, loc='upper right')
    ax[0].set_title('Fortuna swarm location (x 24-34 km on the Ferndale fault, 17-20 km): matched-filter detections start '
                    '~5 weeks before the catalogue', loc='left', fontsize=9)
    ax[1].bar(W.index, W.comcat, width=6, color='k')
    ax[1].axvline(C.SWARM[0], color='k', ls='--', lw=1)
    ax[1].axvline(C.PRESWARM, color='r', ls=':', lw=1.2)
    ax[1].set_ylabel('ComCat events\nper week')
    ax[1].set_xlim(pd.Timestamp('2013-11-01'), pd.Timestamp('2014-09-01'))
    fig.tight_layout()
    fig.savefig(f'{C.FIG}/fortuna2014_swarm_onset_mf.png', dpi=130)
    C.log('saved')


if __name__ == '__main__':
    main()
