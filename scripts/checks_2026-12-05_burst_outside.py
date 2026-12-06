"""Do burst families (>= 50 % of members within 1 day of another member) also have members outside bursts?
Uses f100_90_primary family ids (657 families, unreviewed labels per final review section)."""
import pandas as pd, numpy as np
e = pd.read_csv('data/sci/ferndale_mf/repeaters/events_families.csv', usecols=['time', 'f100_90_primary'], parse_dates=['time'])
e = e[e.f100_90_primary.notna() & (e.f100_90_primary >= 0)].sort_values('time')
rows = []
for fid, g in e.groupby('f100_90_primary'):
    t = g.time.values.astype('datetime64[s]').astype(float) / 86400
    if len(t) < 2: continue
    d = np.diff(t); near = np.zeros(len(t), bool)
    near[:-1] |= d <= 1; near[1:] |= d <= 1
    # episodes: groups separated by > 1 day
    ep = 1 + int((d > 1).sum())
    burst_eps = 0; i = 0
    lab = np.concatenate([[0], np.cumsum(d > 1)])
    sizes = np.bincount(lab)
    rows.append(dict(fid=fid, n=len(t), frac_near=near.mean(), n_isolated=int((~near).sum()), n_episodes=ep,
                     n_burst_episodes=int((sizes >= 2).sum()), span_yr=(t[-1] - t[0]) / 365.25))
f = pd.DataFrame(rows); b = f[f.frac_near >= 0.5]
print('families', len(f), 'burst families', len(b))
print('burst families with >=1 isolated member (>1 d from any other):', (b.n_isolated > 0).sum())
print('burst families with >=2 separate burst episodes:', (b.n_burst_episodes >= 2).sum())
print('burst families with isolated members or >=2 episodes:', ((b.n_isolated > 0) | (b.n_burst_episodes >= 2)).sum())
print('isolated members in burst families:', b.n_isolated.sum(), 'of', b.n.sum())
print('burst families spanning > 1 yr:', (b.span_yr > 1).sum())
