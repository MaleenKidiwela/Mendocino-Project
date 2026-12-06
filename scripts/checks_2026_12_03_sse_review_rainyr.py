# Copied from the Fable plan-review scratchpad (2026-12-03, plans/fortuna2014_sse_story_review.md): quick check 'rainyr'.
import pandas as pd, numpy as np
g = pd.read_csv('/home/seismic/LFE/data/sci/decline/raw/ghcn_USW00024213.csv', parse_dates=['DATE'])
s = (pd.to_numeric(g.PRCP, errors='coerce')/10).fillna(0); s.index=g.DATE
E={2008:.53,2010:1.06,2011:.52,2012:1.22,2014:1.16,2015:.69,2017:.83,2018:1.21,2019:.69,2020:.64,2013:.15}
U={2008:-5.34,2010:-5.89,2011:-6.88,2012:-6.00,2014:-7.12,2015:-5.67,2017:-5.62,2018:-5.67,2019:-4.85,2020:-6.42,2013:-5.15}
rows=[]
for y in E:
    r=s[f'{y}-10-01':f'{y+1}-01-26'].sum(); r2=s[f'{y}-12-01':f'{y+1}-01-26'].sum()
    rows.append((y,r,r2,E[y],U[y]))
d=pd.DataFrame(rows,columns=['yr','rain_Oct_Jan','rain_DecJan','E','U']); print(d.round(2))
o=d[d.yr!=2013]
for c in ['rain_Oct_Jan','rain_DecJan']:
    print(c,'corr E',np.corrcoef(o[c],o.E)[0,1].round(2),'corr U',np.corrcoef(o[c],o.U)[0,1].round(2))
    b=np.polyfit(o[c],o.E,1); bu=np.polyfit(o[c],o.U,1)
    x=d[d.yr==2013][c].values[0]; print('  pred 2013 E',np.polyval(b,x).round(2),'U',np.polyval(bu,x).round(2), 'slopes',b[0]*100,bu[0]*100)
print('corr E,U other yrs',np.corrcoef(o.E,o.U)[0,1].round(2))
