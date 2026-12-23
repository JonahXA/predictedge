"""Score every live forecast in forecasts/weather.csv against the market quote
recorded at issue time. Writes reports/live_events.csv. Run from the repo root."""
import pandas as pd, numpy as np
from predictedge import market
from predictedge.config import WEATHER_SERIES
from predictedge.significance import cluster_bootstrap,diebold_mariano
f=pd.read_csv('forecasts/weather.csv'); f['t']=pd.to_datetime(f.issue_ts,utc=True,format='ISO8601')
m=pd.read_parquet('data/archive/markets.parquet').drop_duplicates('ticker')
m['val']=pd.to_numeric(m.expiration_value,errors='coerce')
f=f.merge(m[['ticker','result','val']],on='ticker',how='left')
rows=[]; why={}
for (ev,ts),g in f.groupby(['event_ticker','issue_ts']):
    st=g.series.iloc[0]; cfg=WEATHER_SERIES[st]; d=market.event_date(ev)
    start=pd.Timestamp(d,tz=cfg['tz'])
    if (g.result=='yes').sum()!=1 or g.result.isna().any(): why['unresolved/partial']=why.get('unresolved/partial',0)+1; continue
    if g.t.iloc[0]>=start: why['late']=why.get('late',0)+1; continue
    b,a=g.yes_bid.to_numpy(float),g.yes_ask.to_numpy(float)
    mid=(b+a)/2; quoted=np.isfinite(mid).all() and mid.sum()>0
    o=(g.result=='yes').to_numpy(float); pm=g.p_model.to_numpy(float); q=mid/mid.sum() if quoted else np.full(len(g),np.nan)
    rows.append(dict(ev=ev,series=st,kind=cfg['kind'],date=d,ts=ts,model=g.model.iloc[0],mu=g.mu.iloc[0],sigma=g.sigma.iloc[0],val=g.val.iloc[0],lead=(start-g.t.iloc[0]).total_seconds()/3600,psum=pm.sum(),msum=mid.sum(),maxsp=(a-b).max(),
      bm=((pm-o)**2).sum(),bk=((q-o)**2).sum(),lm=-np.log(max((pm*o).sum(),1e-4)),lk=-np.log(max((q*o).sum(),1e-4)),hm=o[pm.argmax()],hk=o[q.argmax()] if quoted else np.nan))
R=pd.DataFrame(rows); print(why,len(R)); print(R[['lead','psum','msum','maxsp']].describe().round(3))
R=R.sort_values('ts').drop_duplicates('ev'); R['err']=R.val-R.mu
def rep(n,g):
    g=g.dropna(subset=['bk']); x=(g.bm-g.bk).to_numpy(); lo,hi,p=cluster_bootstrap(x,g.date.astype(str).to_numpy()); dm=diebold_mariano(g.assign(x=x).groupby('date').x.mean().to_numpy())[1]
    print(f"{n:32s} n={len(g):5d} days={g.date.nunique():3d} model {g.bm.mean():.4f} mkt {g.bk.mean():.4f} gap {x.mean():+.4f} CI[{lo:+.4f},{hi:+.4f}] p={p:.4f} dm={dm:.4f} | logl {g.lm.mean():.3f}/{g.lk.mean():.3f} hit {g.hm.mean():.2f}/{g.hk.mean():.2f} | bias {g.err.mean():+.2f} mae {g.err.abs().mean():.2f} sig {g.sigma.mean():.2f} sd {g.err.std():.2f}")
for k in ['high','low']:
    h=R[R.kind==k]; rep(k+' all',h); rep(k+' spread<=.15',h[h.maxsp<=.15])
    for mth in sorted({str(d)[:7] for d in h.date}): rep('  '+mth,h[h.date.astype(str).str[:7]==mth])
R.to_csv('reports/live_events.csv',index=False)
