import sys; sys.path.insert(0,'/home/seismic/LFE/scripts')
# Copied from the Fable plan-review scratchpad (2026-12-03): first count of south-interface events and repeaters 2012-18 for the 2014 plan T3.
R0='/home/seismic/LFE'
import pandas as pd, numpy as np
_g={}; _s=open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read(); exec(_s[:_s.index('Ev = pd.read_csv')], _g); xy=_g['xy']
C=pd.read_csv(f'{R0}/data/sci/repeaters_2008_2026/clusters.csv')
C['t']=pd.to_datetime(C.Time.astype(str).str[:19])
R=pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run_cc_v2_main/reloc.csv').set_index('id')
C['lat']=C.EventID.map(R.lat).fillna(C.Latitude); C['lon']=C.EventID.map(R.lon).fillna(C.Longitude)
C['z']=C.EventID.map(R.depth).fillna(C.depth); C['x'],C['y']=xy(C.lat.values,C.lon.values)
box=C[C.x.between(0,60)&(C.y<-3)&(C.y>-40)&C.z.between(12,30)]
for lab,D in (('all events',box),('fixed_90 rep',box[box.fixed_90>=0])):
    s=D[(D.t>='2012-01-01')&(D.t<'2019-01-01')]
    print(lab, s.groupby(s.t.dt.year).size().to_dict(), 'Mc?', s.Magnitude.quantile([.1,.5]).values)
    print(' pre 2012-01..2014-03-10', ((s.t<'2014-03-10')).sum(), ' post 2014-06..2016-08', ((s.t>='2014-06-20')&(s.t<'2016-09-01')).sum())
    print(' M>=1.5:', s[s.Magnitude>=1.5].groupby(s.t.dt.year).size().to_dict())
