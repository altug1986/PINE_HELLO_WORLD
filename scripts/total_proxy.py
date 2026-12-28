"""TOTAL_PROXY 5m: CRYPTOCAP:TOTAL benzeri = ilk 125 coin toplami (fiyat x dolasimdaki arz).
Gunluk cap/arz: CoinMetrics community (CC BY-NC 4.0). Gun ici fiyat: Binance 1m (spot, yoksa perp).
Nedensel: D gununun arzi ve ilk-125 listesi yalniz D-1 ve oncesinden gelir."""
import io, zipfile, urllib.request, urllib.error, json, gzip, time, datetime as dt
import numpy as np, pandas as pd, concurrent.futures as cf, multiprocessing as mp
OUT='data/TOTAL_PROXY'; LOG=[]
START=pd.Timestamp('2020-01-01'); END=pd.Timestamp(dt.datetime.now(dt.timezone.utc).date())-pd.Timedelta('1D')
P0=START-pd.Timedelta('5D')
FLAT=set('usdt usdc busd dai tusd usdp husd frax fdusd usde usds usd1 pyusd usdd usdg usdf rlusd bfusd usdy usd0 gusd susd lusd ust ustc usdn mim fei usdx usdtb buidl eurc eurs crvusd gho deusd usdb usdk paxg xaut leo'.split())
SYM={'miota':'IOTA','bttc':'BTTC','render':'RENDER','sky':'SKY','bsv':'BSV'}
OLD={'render':'RNDR','pol':'MATIC','sky':'MKR','s':'FTM'}     # isim degisikligi
def log(*a): s=' '.join(map(str,a)); print(s,flush=True); LOG.append(s)
def get(u,t=60,n=3):
    for k in range(n):
        try: return urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'Mozilla/5.0'}),timeout=t).read()
        except urllib.error.HTTPError as e:
            if e.code in (404,400,401,403): return None
            time.sleep(3*(k+1))
        except Exception: time.sleep(3*(k+1))
    return None

def load_caps():
    U=pd.read_csv(f'{OUT}/caps_daily_musd.csv.gz',index_col='date',parse_dates=True)*1e6
    last=U.dropna(how='all').index[-1]; cols=list(U); new={}
    for i in range(0,len(cols),40):
        u=('https://community-api.coinmetrics.io/v4/timeseries/asset-metrics?assets='+','.join(cols[i:i+40])+
           f'&metrics=CapMrktEstUSD&frequency=1d&start_time={last.date()}&page_size=10000&ignore_unsupported_errors=true&ignore_forbidden_errors=true')
        while u:
            b=get(u)
            if not b: log('CM API yok, grup',i); break
            j=json.loads(b)
            for r in j.get('data',[]):
                if r.get('CapMrktEstUSD'): new.setdefault(r['asset'],{})[pd.Timestamp(r['time'][:10])]=float(r['CapMrktEstUSD'])
            u=j.get('next_page_url'); time.sleep(.7)
    log('CoinMetrics repo sonu',last.date(),'| API ile gelen coin',len(new),'son gun',max((max(v) for v in new.values()),default=None))
    U=U.reindex(pd.date_range(U.index[0],END))
    for a,v in new.items():
        s=pd.Series(v); s=s[s.index<=END]; o=U[a].dropna()
        if len(s) and len(o) and .3<s.iloc[0]/o.iloc[-1]<3:
            m=s.rolling(31,center=True,min_periods=1).median(); s=s[(s/m<5)&(s/m>.2)]
            U.loc[s.index[s.index>last],a]=s[s.index>last]
    return U,last

def kl(kind,s,per):
    base='https://data.binance.vision/data/'+('spot' if kind=='s' else 'futures/um')
    f='monthly' if len(per)==7 else 'daily'
    b=get(f'{base}/{f}/klines/{s}/1m/{s}-1m-{per}.zip',90)
    if not b: return None
    z=zipfile.ZipFile(io.BytesIO(b)); raw=z.read(z.namelist()[0])
    d=pd.read_csv(io.BytesIO(raw),header=None,usecols=[0,1,2,3,4,7],skiprows=0 if raw[:1].isdigit() else 1).to_numpy(float)
    if d[0,0]>1e14: d[:,0]//=1000
    return d

def coin(a):
    """a icin 1m o,h,l,c,qv; aylik spot -> perp yedek"""
    N=int((END+pd.Timedelta('1D')-P0)/pd.Timedelta('1min')); X=np.full((5,N),np.nan,np.float64); X[4]=0
    names=[SYM.get(a,a.upper())]+([OLD[a]] if a in OLD else [])
    mons=MON[a]; cur=END.strftime('%Y-%m'); jobs=[]
    for m in mons:
        jobs.append([m] if m!=cur else [f'{cur}-{d:02d}' for d in range(1,END.day+1)])
    def one(per):
        for n in names:
            for kind in 'sf':
                d=kl(kind,n+'USDT',per)
                if d is not None and len(d): return d
    miss=0
    with cf.ThreadPoolExecutor(8) as ex:
        for per,d in zip([p for j in jobs for p in j],ex.map(one,[p for j in jobs for p in j])):
            if d is None: miss+=1; continue
            i=((d[:,0]/1000-P0.timestamp())//60).astype(np.int64); k=(i>=0)&(i<N); i=i[k]; d=d[k]
            for q in range(5): X[q,i]=d[:,q+1]
    if np.isnan(X[3]).all(): return a,None,miss
    c=pd.Series(X[3]).ffill(limit=720).to_numpy(); nan=np.isnan(X[0]); X[3]=c
    for q in range(3): X[q][nan]=c[nan]
    D=N//1440; eod=c.reshape(D,1440)[:,-1]                         # gun sonu kapanis
    cap=CAP[a].to_numpy(); sup=pd.Series(cap/eod)
    med=sup.rolling(5,min_periods=1).median().ffill().to_numpy()    # arz (5 gun medyan, son bilinen)
    S=np.r_[np.nan,med[:-1]]; ref=np.r_[np.nan,eod[:-1]]
    ok=ELIG[a].to_numpy()&np.isfinite(S)&np.isfinite(ref)&(np.isfinite(c.reshape(D,1440)).all(1))
    S=np.where(ok,S,0.); ref=np.where(ok,ref,0.)
    Y=np.nan_to_num(X.reshape(5,D,1440)); Y[:4]*=S[None,:,None]; Y[4]*=ok[:,None]
    return a,(Y.reshape(5,N),ok,S*ref),miss

if __name__=='__main__':
    CAP,cmlast=load_caps(); CAP=CAP.reindex(pd.date_range(P0,END))
    F=CAP.ffill(limit=10); tail=F.index>cmlast; F[tail]=CAP.ffill()[tail]
    RK=F.shift(1).rank(axis=1,ascending=False); ELIG=RK<=125
    mm=(RK<=70)&F.columns.isin([c for c in F if c not in FLAT]); MON={}
    for a in F:
        m=sorted({d.strftime('%Y-%m') for d in F.index[mm[a]]}|{(d-pd.Timedelta('6D')).strftime('%Y-%m') for d in F.index[mm[a]]})
        m=[x for x in m if x>=P0.strftime('%Y-%m')]
        if m: MON[a]=m
    A=sorted(MON,key=lambda a:-len(MON[a])); log('coin',len(A),'coin-ay',sum(map(len,MON.values())))
    D=len(F); N=D*1440; tot=np.zeros((5,N)); alt=np.zeros((4,N)); altref=np.zeros(D); covref=np.zeros(D); COV={}; chk={}
    with mp.get_context('fork').Pool(4) as pool:
        for a,r,miss in pool.imap_unordered(coin,A):
            if r is None: log('fiyat yok:',a); continue
            Y,ok,ref=r; tot+=Y; COV[a]=ok; covref+=ref
            if a not in('btc','eth'): alt+=Y[:4]; altref+=ref
            if a in('btc','eth','bnb','xrp','sol'): chk[a]=Y[3]
            del Y,r
    COV=pd.DataFrame(COV,index=F.index).reindex(columns=F.columns,fill_value=False)
    E=F.shift(1).where(ELIG&~COV); fl=[c for c in E if c in FLAT]; flat=E[fl].sum(axis=1).to_numpy(); rest=E.drop(columns=fl).sum(axis=1).to_numpy()
    k=np.divide(rest,altref,out=np.zeros(D),where=altref>0)
    tot[:4]+=np.repeat(flat,1440)+alt*np.repeat(k,1440)              # listede olmayan altlar alt-sepetle, stabiller sabit
    s0=int((START-P0)/pd.Timedelta('1min')); T=tot[:,s0:]
    # gun basi arz/liste sicramasi: gun icine dogrusal yayilir (gun basinda bilinir, nedensel; gun sonu seviyesi degismez)
    G=T[:4].reshape(4,-1,1440); f=np.ones(G.shape[1]); f[1:]=G[3,:-1,-1]/G[0,1:,0]
    log('yayilan gun basi sicrama bp: medyan %.1f p95 %.1f maks %.0f'%tuple(np.r_[np.median(abs(f-1)),np.quantile(abs(f-1),.95),abs(f-1).max()]*1e4))
    G*=1+(f-1)[None,:,None]*(1-np.arange(1440)/1439)[None,None,:]
    n=T.shape[1]//5; Z=T.reshape(5,n,5)
    o=Z[0,:,0]; c=Z[3,:,-1]; hi=np.maximum(Z[0].max(1),Z[3].max(1)); lo=np.minimum(Z[0].min(1),Z[3].min(1))
    t=int(START.timestamp())*1000+np.arange(n)*300000
    df=pd.DataFrame({'time':t,'datetime_utc':pd.to_datetime(t,unit='ms').strftime('%Y-%m-%d %H:%M'),
      'open':o/1e6,'high':hi/1e6,'low':lo/1e6,'close':c/1e6,'high_max':Z[1].max(1)/1e6,'low_min':Z[2].min(1)/1e6,'quote_volume':Z[4].sum(1)/1e6})
    for q in df.columns[2:8]: df[q]=df[q].round(0).astype('int64')
    df.quote_volume=df.quote_volume.round(1)
    yr=pd.to_datetime(df.time,unit='ms').dt.year
    for y,g in df.groupby(yr): g.to_csv(f'{OUT}/TOTAL_PROXY_5m_UTC_{y}.csv.gz',index=False)
    # denetim
    log('satir',len(df),df.datetime_utc.iloc[0],'->',df.datetime_utc.iloc[-1],'| bos/sifir',int((df.close<=0).sum()+df.isna().sum().sum()),'| OHLC hata',int(((df.high<df[['open','close']].max(axis=1))|(df.low>df[['open','close']].min(axis=1))).sum()))
    cv=pd.Series(covref/(covref+flat+rest),index=F.index)[START:]; tt=pd.Series(covref+flat+rest,index=F.index)[START:]
    log('1m fiyatli pay % yil ort',(cv.groupby(cv.index.year).mean()*100).round(1).to_dict()); log('stabil/sabit pay %',((pd.Series(flat,F.index)[START:]/tt).groupby(tt.index.year).mean()*100).round(1).to_dict())
    p=df.close.shift(); j=(df.open/p-1).abs()*1e4; mid=df.datetime_utc.str.endswith('00:00')
    log('gun basi sicrama bp: medyan %.2f p95 %.2f p99 %.2f maks %.1f | gun ici p99 %.2f'%(j[mid].median(),j[mid].quantile(.95),j[mid].quantile(.99),j[mid].max(),j[~mid].quantile(.99)))
    log('en buyuk gun basi sicramalar',[(df.datetime_utc[i][:10],round(j[i])) for i in j[mid].nlargest(12).index])
    log('en buyuk 5m hareketler %',[(df.datetime_utc[i],round((df.close[i]/p[i]-1)*100,2)) for i in (df.close/p-1).abs().nlargest(8).index])
    eod=df.close[df.datetime_utc.str.endswith('23:55')].to_numpy(); cm=F.where(F.rank(axis=1,ascending=False)<=125).sum(axis=1)[START:].to_numpy()/1e6
    q=(eod/cm-1)[:(cmlast-START).days]; log('gun sonu vs CoinMetrics ilk125 %%: medyan %.2f |p95| %.2f'%(np.median(q)*100,np.quantile(abs(q),.95)*100))
    log('yil sonu/son T$',{int(y):round(g.close.iloc[-1]/1e6,3) for y,g in df.groupby(yr)}); log('ATH',df.datetime_utc[df.high.idxmax()],round(df.high.max()/1e6,3))
    b=pd.Series(chk['btc'][s0:].reshape(-1,5)[:,-1]).pct_change(); log('BTC ile 5m korelasyon',round(b.corr(df.close.pct_change()),3))
    for u,f in (('https://api.coingecko.com/api/v3/global',lambda x:x['data']['total_market_cap']['usd']),('https://api.coinpaprika.com/v1/global',lambda x:x['market_cap_usd'])):
        try: log('bagimsiz canli seviye',u.split('/')[2],round(f(json.loads(get(u)))/1e12,3),'T$',dt.datetime.now(dt.timezone.utc).strftime('%F %H:%M'))
        except Exception as e: log('canli seviye alinamadi',u,e)
    open(f'{OUT}/LOG.txt','w').write('\n'.join(LOG)+'\n')
