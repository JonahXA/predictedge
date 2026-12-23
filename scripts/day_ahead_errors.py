"""Day-ahead archive forecast vs official value for every settled event
(~1 min, cached). Input to live_counterfactual.py. Run from the repo root."""
import pandas as pd, numpy as np, time
from predictedge import weather, market
from predictedge.config import WEATHER_SERIES, PRIOR_N
m=pd.read_parquet('data/archive/markets.parquet'); m=m[m.series_ticker.isin(WEATHER_SERIES)].copy()
m['val']=pd.to_numeric(m.expiration_value,errors='coerce'); m=m.dropna(subset=['val']); m['d']=m.event_ticker.map(market.event_date)
t0=time.time(); out=[]
for st,cfg in WEATHER_SERIES.items():
    off=m[m.series_ticker==st].groupby('d').val.first().sort_index()
    try: h=weather.ensemble_highs(cfg['lat'],cfg['lon'],cfg['tz'],off.index.min(),off.index.max(),kind=cfg['kind'])
    except Exception as e: print(st,'ERR',str(e)[:100],flush=True); continue
    mean,sp=h.mean(axis=1),h.std(axis=1,ddof=0)
    for d,v in off.items():
        if d in mean.index and pd.notna(mean[d]): out.append((st,cfg['kind'],d,v,mean[d],sp[d],h.shape[1]))
    print(st,len(off),round(time.time()-t0),flush=True)
    pd.DataFrame(out,columns=['st','kind','d','val','fc','spread','k']).to_csv('data/cache/day_ahead_errors.csv',index=False)
