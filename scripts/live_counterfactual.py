"""What the corrected model would have scored on the live events, and whether
a rolling bias window helps. EXPLORATORY: run after the outcomes were known.
Needs live_score.py and day_ahead_errors.py first."""
import pandas as pd, numpy as np, datetime as dt
from predictedge.models.baseline import ErrorState, bin_probs
from predictedge.significance import cluster_bootstrap
b=pd.read_csv('data/cache/day_ahead_errors.csv'); b['d']=pd.to_datetime(b.d).dt.date; b['e']=b.val-b.fc
print(b.groupby(['kind',b.d.astype(str).str[:7]]).e.agg(['size','mean',lambda x:x.abs().mean()]).round(2))
R=pd.read_csv('reports/live_events.csv'); R['d']=pd.to_datetime(R.date).dt.date
f=pd.read_csv('forecasts/weather.csv'); m=pd.read_parquet('data/archive/markets.parquet').drop_duplicates('ticker')[['ticker','result']]
f=f.merge(m,on='ticker'); G={k:g for k,g in f.groupby(['event_ticker','issue_ts'])}
H={st:g.sort_values('d') for st,g in b.groupby('st')}
rows=[]
for r in R.itertuples():
    h=H.get(r.series); 
    if h is None: continue
    t=h[h.d==r.d]
    if t.empty: continue
    past=h[h.d<=r.d-dt.timedelta(days=2)]; g=G[(r.ev,r.ts)]
    bins=list(zip(g.strike_type,g.floor,g.cap)); o=(g.result=='yes').to_numpy(float); w={'d':r.d,'kind':r.kind,'issued':r.bm,'market':r.bk}
    for n,win in [('all',9999),('60',60),('30',30),('15',15)]:
        q=past[past.d>r.d-dt.timedelta(days=2+win)]; s=ErrorState(q.e.tolist(),q.spread.tolist())
        p=bin_probs(t.fc.iloc[0]+s.bias,s.sigma_for(t.spread.iloc[0]),bins); w[n]=((p-o)**2).sum(); w['mae_'+n]=abs(t.val.iloc[0]-t.fc.iloc[0]-s.bias)
    rows.append(w)
C=pd.DataFrame(rows).dropna(); C['mon']=C.d.astype(str).str[:7]; print(len(C)); cols=['issued','all','60','30','15','market','mae_all','mae_30']
print(C.groupby('kind')[cols].mean().round(4)); print(C.groupby(['kind','mon'])[cols].mean().round(3))
for k in ['high','low']:
    c=C[C.kind==k]; dd=c.d.astype(str).to_numpy()
    for n,x in [('issued-mkt',c.issued-c.market),('all-mkt',c['all']-c.market),('30-mkt',c['30']-c.market),('30-all',c['30']-c['all']),('all-issued',c['all']-c.issued)]: print(k,n,[round(v,4) for v in (x.mean(),*cluster_bootstrap(x.to_numpy(),dd))])
