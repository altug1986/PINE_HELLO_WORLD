import math
import re, json, sys, numpy as np, pandas as pd, base64, gzip
from datetime import datetime, timedelta, timezone
from collections import defaultdict, Counter
from functools import lru_cache
from openpyxl import load_workbook
from pathlib import Path
MINUTE=60000; TZ=timezone(timedelta(hours=3))
def iso(v): return datetime.fromtimestamp(v/1000,TZ).isoformat(timespec="minutes")
def stamp(v):
    if isinstance(v,str): v=datetime.fromisoformat(v)
    return int(v.replace(tzinfo=TZ).timestamp()*1000) if v.tzinfo is None else int(v.timestamp()*1000)
J=json.load(open('/home/claude/lim/data_49.json')); L0=J['L']; T0=J['t0']
TEND=stamp('2026-12-06T03:00'); LN=(TEND-T0)//600000+1
GRIDN=T0+np.arange(LN)*600000; SUB0=int(np.searchsorted(GRIDN,stamp('2026-07-01T00:00'))); GRID=GRIDN[SUB0:]; TARGET=int(GRID[-1])
PRICE_START=stamp('2025-03-01T03:00'); NMIN=(TARGET+3*3600*1000-PRICE_START)//MINUTE+10
BOOK={}
for s,f in {'XMR':'XMRUSDT','DOGE':'DOGEUSDT','LTC':'LTCUSDT','BTCDOM':'BTCDOMUSDT','ZEC':'ZECUSDT','PEPE':'1000PEPEUSDT','BAT':'BATUSDT','ETC':'ETCUSDT','ADA':'ADAUSDT','SUSHI':'SUSHIUSDT'}.items():
    d=pd.read_csv(f'/home/claude/bt/data/{f}_1m.csv'); a=np.full((NMIN,4),np.nan); d=d[(d.time>=PRICE_START)&(d.time<PRICE_START+NMIN*MINUTE)]
    a[((d.time.values-PRICE_START)//MINUTE).astype(int)]=d[['open','high','low','close']].values
    if s=='BTCDOM': a=pd.DataFrame(a).ffill().values
    BOOK[s]=a
TICK={"XMR":.01,"DOGE":.00001,"LTC":.01,"BTCDOM":.1,"ZEC":.01,"PEPE":.0000001,"BAT":.0001,"ETC":.001,"ADA":.0001,"SUSHI":.0001}
SOURCE={}
code=open('/home/claude/lim/hk/mtm-work/replay.py').read()
for name in ('export','instant_events','resolve_exit','manu_stop','value'):
    exec(re.search(r'(@lru_cache\n)?def '+name+r'\(.*?(?=\n(?:def |@lru_cache|JOIN|CFG|# The panel))',code,re.S).group(0))
exec(open('/home/claude/lim/hk/mtm-work/rev10.py').read())
def pinets_legs(run,tf):
    t=pd.read_csv(f'{run}/trades.csv'); legs=[]
    for i,r in enumerate(t.itertuples()):
        legs.append(dict(entry=int(r.entry_time_ms)+tf*MINUTE,exit=int(r.exit_time_ms)+tf*MINUTE,ep=r.entry_price,xp=r.exit_price,side=1 if r.side=='long' else -1,qty=r.qty,net=r.pnl,command=str(r.exit_id),id=i+1))
    rj=json.load(open(f'{run}/report.json'))
    return sorted(legs,key=lambda p:p['entry'])
R9=np.cumsum(np.frombuffer(gzip.decompress(base64.b64decode(J['b64'])),dtype='<i4').reshape(J['rows'],L0).astype(np.int64),axis=1)*J['scale']
kold=L0-1-SUB0   # eski son nokta (24 Kas 08:30) alt ızgarada
def splice(i,r,lab):
    old=R9[i]; a=int(np.searchsorted(GRID,stamp('2026-11-01T00:00')))
    inc_old=(old[SUB0+a:L0]-old[SUB0+a]); inc_new=(r[a:kold+1]-r[a])
    w=lambda x:np.diff(x[::1008]) if len(x)>1008 else np.diff(x[[0,-1]])
    print(f'{lab}: 1–24 Kas eski satır {inc_old[-1]*500:+.2f} | yeniden yürütme {inc_new[-1]*500:+.2f} (500$ başına) | uzatma 30 Kas 03:00→5 Ara 02:50 {(r[-1]-r[kold])*500:+.2f}',flush=True)
    for d0 in ('2026-11-05T00:00','2026-11-17T00:00','2026-11-24T00:00'):
        b=int(np.searchsorted(GRID,stamp(d0))); print(f'   {d0[:10]}→30 Kas: eski {(old[L0-1]-old[SUB0+b])*500:+.2f} | yeni {(r[kold]-r[b])*500:+.2f}')
    return np.r_[old, old[-1]+(r[kold+1:]-r[kold])]
OUT={}
def run_leg(i,lab,legs,meta,rule):
    r,cnt,lg=value(legs,meta,rule,grid=GRID,include_log=True); OUT[i]=splice(i,r-r[0],lab)
M=lambda sym,tf,slip,rate=0.0004:dict(rate=rate,tf=tf,slip=slip,symbol=sym,range='',filename='')

RAW={}
for s,f in {'XMR':'XMRUSDT','DOGE':'DOGEUSDT','LTC':'LTCUSDT','BTCDOM':'BTCDOMUSDT','ZEC':'ZECUSDT','PEPE':'1000PEPEUSDT','BAT':'BATUSDT','ETC':'ETCUSDT','ADA':'ADAUSDT','SUSHI':'SUSHIUSDT'}.items():
    d=pd.read_csv(f'/home/claude/bt/data/{f}_1m.csv'); RAW[s]=(d.time.values.astype(np.int64),d.open.values,d.high.values,d.low.values,d.close.values)
def lim_leg(sym,TR,dist,wait=200):
    tm,O,H,Lo,C=RAW[sym]; CG=C[np.clip(np.searchsorted(tm,GRID-60000),0,len(tm)-1)]; tk=TICK[sym]; D=np.zeros(len(GRID))
    for s,sd,ps,rr,rate in TR:
        if s<GRID[0] or s>GRID[-1]: continue
        raw=ps*(1-sd*dist); pl=(math.floor(raw/tk+1e-9)*tk) if sd>0 else (math.ceil(raw/tk-1e-9)*tk)
        i0=np.searchsorted(tm,s)
        if i0>=len(tm): continue
        xf=min(x for x,_,_ in rr); i1=min(np.searchsorted(tm,s+wait*60000),np.searchsorted(tm,xf)); fill=None
        if i1>i0:
            hit=(Lo[i0:i1]<=pl+1e-12) if sd>0 else (H[i0:i1]>=pl-1e-12); k=np.argmax(hit)
            if hit[k]: j=i0+k; fill=(tm[j]+60000,min(O[j],pl) if sd>0 else max(O[j],pl))
        k0=np.searchsorted(GRID,s)
        for x,q,p in rr:
            kx=np.searchsorted(GRID,x); om=lambda a,b: sd*q*(CG[a:b]-ps)-rate*q*ps
            if fill is None: D[k0:kx]-=om(k0,kx); D[kx:]-=p
            else: kf=np.searchsorted(GRID,fill[0]); kk=min(kf,kx); D[k0:kk]-=om(k0,kk); D[kk:]+=q*(ps-fill[1])*sd
    return D
def leg_ext(i,lab,legs,meta,rule,dist,src):
    r,cnt,lg=value(legs,meta,rule,grid=GRID,include_log=True); r=r-r[0]
    g=defaultdict(list); hdr={}
    for row in lg:
        ident,en,ex,sd,ep,xp,qty,typ,pnl=row; g[ident].append((stamp(ex) if ex else TARGET+MINUTE,qty/500,pnl)); hdr[ident]=(stamp(en),sd,ep)
    D=lim_leg(meta['symbol'],[(hdr[k][0],hdr[k][1],hdr[k][2],v,meta['rate']) for k,v in g.items()],dist) if dist else 0*r
    OUT[i]=splice(i,r+D,lab); SRCN[i]=src
SRCN={}
TVP='/mnt/user-data/uploads/'
import glob
def X(tag): return glob.glob(TVP+'*_'+tag+'.xlsx')[0]



import csv as _csv
from datetime import datetime as _dt
SOURCE['2e70e']=Path(X('2e70e')); SOURCE['f9100']=Path(X('f9100')); SOURCE['5bd70']=Path(glob.glob(TVP+'*_5bd70.xlsx')[0])
def csv_legs(path,tf,base):
    rows=defaultdict(dict)
    for r in _csv.reader(open(path,encoding='utf-8-sig')):
        if not r or not r[0].isdigit(): continue
        k=int(r[0])
        if 'girişi' in r[1]: rows[k]['e']=r
        elif 'çıkışı' in r[1] and r[2] not in ('Açık','Open'): rows[k]['x']=r
    legs=[]
    for k,v in rows.items():
        e=v['e']; x=v.get('x'); side=1 if e[1].startswith('Uzun') else -1
        legs.append(dict(entry=stamp(_dt.strptime(e[2],'%Y-%m-%d %H:%M'))+tf*MINUTE,exit=stamp(_dt.strptime(x[2],'%Y-%m-%d %H:%M'))+tf*MINUTE if x else None,
            ep=float(e[4]),xp=float(x[4]) if x else None,side=side,qty=float(e[5]),net=float(x[7]) if x else None,command=x[3] if x else '',id=k))
    return sorted(legs,key=lambda p:p['entry']),{**base,'filename':Path(path).name}

from collections import defaultdict

C=[(8,'BTCDOM V4.7M e55e2','e55e2',('DOM',10,[(2,.05),(5,.45)],None,None),0.00001),
   (9,'Trinity SA2 6cf35','6cf35',('TRIN',10,[(5,.30)],None,None),0.00001),
   (10,'Polaris ba596','ba596',('POL',10,[],None,None),0.00001)]
for i,lab,tag,rule,dist in C:
    SOURCE[tag]=Path(X(tag)); legs,meta=export(tag)
    print(lab,'işlem',len(legs),meta['range'],'slip',meta['slip'],'kom',meta['rate'],'tf',meta['tf'],flush=True)
    leg_ext(i,lab,legs,meta,rule,dist,'TV')
np.savez('/home/claude/ext5/ext9.npz',**{f'l{k}':v for k,v in OUT.items()}); print('tamam')
