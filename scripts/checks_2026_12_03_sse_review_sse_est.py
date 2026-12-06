# Copied from the Fable plan-review scratchpad (2026-12-03, plans/fortuna2014_sse_story_review.md): quick check 'sse_est'.
import sys, numpy as np, pandas as pd
sys.path.insert(0,'/home/seismic/LFE/scripts')
import sci_gnss as G, sci_dose_response as DR
R='/home/seismic/LFE'
d=pd.read_csv(f'{R}/data/sci/fortuna2014_onset/gnss_offsets.csv')
st=d[(d.config=='DecJan')&(d.variant=='resid')].dropna(subset=['dE']).drop_duplicates('sta')
e,n=G.en_lfe(st.lat.values,st.lon.values); P=np.column_stack([e,n,np.zeros(len(e))])
near=st.dist_fortuna.values<=45
S=pd.read_csv(f'{R}/data/slab/cas_slab2_dep_02.24.18.xyz',header=None,names=['lon','lat','dep']).dropna()
S['lon']=np.where(S.lon>180,S.lon-360,S.lon); S['z']=-S.dep
def plane(la0,la1,z0,z1,lo0=-130,lo1=-120):
    s=S[S.lat.between(la0,la1)&S.z.between(z0,z1)&S.lon.between(lo0,lo1)]
    ee,nn=G.en_lfe(s.lat.values,s.lon.values)
    c,*_=np.linalg.lstsq(np.column_stack([np.ones(len(ee)),ee,nn]),s.z.values,rcond=None)
    dip=np.degrees(np.arctan(np.hypot(c[1],c[2]))); strike=(np.degrees(np.arctan2(c[1],c[2]))-90)%360
    e0,n0=G.en_lfe(s.lat.mean(),s.lon.mean()); z=c[0]+c[1]*e0+c[2]*n0
    L=(la1-la0)*111.195/max(abs(np.cos(np.radians(strike))),0.5); W=(z1-z0)/np.sin(np.radians(dip))
    return dict(e=float(e0),n=float(n0),dep=float(z),strike=strike,dip=dip,L=L,W=W,lat=s.lat.mean(),lon=s.lon.mean())
geo=pd.read_csv(f'{R}/data/sci/fortuna2014_onset/gnss_source_geometry.csv').set_index('model')
g=geo.loc['deepT']; eT,nT=G.en_lfe(g.lat,g.lon)
src={'nearN 40.65-41.3N 10-35km':plane(40.65,41.3,10,35),'nearS 40.25-40.55N 10-35km':plane(40.25,40.55,10,35),
     'downdip 40.25-41.3N 35-50km':plane(40.25,41.3,35,50),
     'tremor patch (deepT)':dict(e=eT,n=nT,dep=g.dep,strike=g.strike,dip=g.dip,L=g.L,W=g.W,lat=g.lat,lon=g.lon)}
# load pattern (uniform land unloading, from the reviewed script)
import importlib; A=importlib.import_module('sci_fortuna2014_gps')
Ld=A.green_load(st.reset_index(drop=True))   # mm per -1 m water
FE,FN,FZ=40.586,-124.086,18.0
fe,fn=G.en_lfe(FE,FN)
lam=mu=30e9
def coul(srcs,strike,dip,rake,mup=0.4):
    eps=DR.strain_fd(srcs,np.array([[fe,fn,-FZ]]))[0]
    sig=lam*np.trace(eps)*np.eye(3)+2*mu*eps
    s=np.radians(strike); dp=np.radians(dip); r=np.radians(rake)
    # Aki-Richards normal (ENU)
    nrm=np.array([np.cos(s)*np.sin(dp),-np.sin(s)*np.sin(dp),np.cos(dp)])
    ust=np.array([np.sin(s),np.cos(s),0]); udip=np.array([-np.cos(s)*np.cos(dp),np.sin(s)*np.cos(dp),-np.sin(dp)])
    # slip vector of hanging wall: cos r * strike + sin r * (up-dip) ; up-dip = -udip
    sl=np.cos(r)*ust+np.sin(r)*(-udip)
    t=sig@nrm; tau=t@sl; sn=t@nrm
    return tau+mup*sn, tau, sn
def stats(U):
    netE=np.median(U[:,0]); nf=np.median(U[near,0])-np.median(U[~near,0])
    return netE,nf,np.median(U[:,2])
def tdemean(U): return U-np.median(U,0)
lp=tdemean(Ld)
print('load: per -1 m: netE %.2f nf %.2f netU %.2f'%stats(Ld))
for k,v in src.items():
    r=DR.Rect(v['e'],v['n'],v['dep'],v['strike'],v['dip'],90.0,v['L'],v['W'],1.0)
    U=r.disp(P)*1e3   # mm per m
    nE,nf,nU=stats(U)
    s_net=-0.8/nE; s_nf=-0.4/nf
    mw=lambda s:(np.log10(abs(s)*v['L']*v['W']*1e6*30e9)-9.1)/1.5
    up=tdemean(U); c=np.sum(up*lp)/np.sqrt(np.sum(up**2)*np.sum(lp**2))
    ratio=np.median(np.abs(U[near,0]))/np.median(np.abs(U[near,2]))
    print(f"{k}: geom dep {v['dep']:.0f} str {v['strike']:.0f} dip {v['dip']:.0f} L {v['L']:.0f} W {v['W']:.0f} | per 1 m: netE {nE:+.2f} nf {nf:+.2f} netU {nU:+.2f}")
    print(f"   slip for netE -0.8: {s_net*1e3:.0f} mm Mw {mw(s_net):.2f} (U {nU*s_net:+.2f}, nf {nf*s_net:+.2f}) | for nf -0.4: {s_nf*1e3:.0f} mm Mw {mw(s_nf):.2f} (netE {nE*s_nf:+.2f}, U {nU*s_nf:+.2f}); |E|/|U| near {ratio:.2f}; corr w/ load after T removed {c:+.2f}")
    for sc,lab in ((s_net,'netE'),(s_nf,'nf')):
        rr=DR.Rect(v['e'],v['n'],v['dep'],v['strike'],v['dip'],90.0,v['L'],v['W'],sc)
        cf1=coul([rr],73,88,0); cf1b=coul([rr],253,88,0)
        cf2=coul([rr],v['strike'],v['dip'],90)
        print(f"   CFS@swarm ({lab}) vertical az73 LL: {cf1[0]/1e3:+.2f} kPa (tau {cf1[1]/1e3:+.2f}, sn {cf1[2]/1e3:+.2f}); az253 rake0: {cf1b[0]/1e3:+.2f}; slab-top thrust: {cf2[0]/1e3:+.2f} kPa (tau {cf2[1]/1e3:+.2f})")
print('---- near(<=45)/far medians; fraction of far stations south of 40.3N:', np.mean(st.lat.values[~near]<40.3).round(2))
obs=np.array([np.median(st.dE.values[near]),np.median(st.dE.values[~near])]); print('obs resid DecJan E near/far',obs.round(2))
for k,v in src.items():
    U=DR.Rect(v['e'],v['n'],v['dep'],v['strike'],v['dip'],90.0,v['L'],v['W'],1.0).disp(P)*1e3
    a=np.array([np.median(U[near,0]),np.median(U[~near,0])]); s=a@obs/(a@a)
    print(k,'per m near/far E',a.round(2),'best LS slip mm',round(s*1e3,1),'pred',(a*s).round(2),'near U',round(np.median(U[near,2])*s,2))
print('load per -1 m: U near/far med',np.median(Ld[near,2]).round(1),np.median(Ld[~near,2]).round(1),'U sd',Ld[:,2].std().round(1),'E near/far',np.median(Ld[near,0]).round(2),np.median(Ld[~near,0]).round(2),'N',np.median(Ld[:,1]).round(2))
print('obs DecJan resid N near/far',np.median(st.dN.values[near]).round(2),np.median(st.dN.values[~near]).round(2))
