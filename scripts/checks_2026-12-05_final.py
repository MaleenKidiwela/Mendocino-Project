"""quick checks on data/sci/ferndale_mf/final (2026-12-05): burst+repeater families with quasi-periodic episode recurrence,
A relocated by tier, overlap classes by rep_type."""
import pandas as pd
FIN = 'data/sci/ferndale_mf/final'
F = pd.read_csv(f'{FIN}/ferndale_repeater_families.csv')
br = F[F.rep_type == 'burst+repeater']
qp = br[(br.n_episodes >= 3) & (br.episode_cv < 1) & (br.episode_span_d >= 365)]
print('burst+repeater with episode recurrence >= 3 episodes, CV < 1, span >= 1 yr:', len(qp), 'of', len(br))
print(F.groupby('rep_type')[['n', 'n_episodes', 'n_isolated']].median())
A = pd.read_csv(f'{FIN}/ferndale_mf_catalog.csv', usecols=['tier', 'reloc'])
print(A.groupby('tier').reloc.mean().round(3))
print(pd.crosstab(F.rep_type + '/' + F.rep_subtype.fillna(''), F.overlap_MM2018_3MPa_2x))
