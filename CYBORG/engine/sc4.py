import json,base64,gzip,numpy as np
from scipy.stats import spearmanr
J=json.load(open('/home/claude/lim/data_63.json')); L=J['L']
S=np.cumsum(np.frombuffer(gzip.decompress(base64.b64decode(J['b64'])),dtype='<i4').reshape(J['rows'],L).astype(np.int64),axis=1)*J['scale']
LEG=S[:20]
NEW=np.array([119,98,72,88,80,78,262,238,634,450,255,298,240,230,283,200,298,145,126,105.])
def comp(e,tot):
    n=len(e); days=(n-1)/144; pk=np.maximum.accumulate(e); dd=(pk-e)/tot*100; M=dd.max()
    R=(e[-1]-e[0])/tot*100*365/days
    w=30*144; st=144; idx=range(0,n-w,st)
    r30=np.array([((np.maximum.accumulate(e[s:s+w])-e[s:s+w]).max()) for s in idx])/tot*100
    p95,p99=np.percentile(r30,[95,99]); Dt=(p95+p99+r30[r30>=p95].mean())/3
    Sm=(12*np.diff(e).std(ddof=1)+np.sqrt(24)*(e[6::6]-e[:-6:6]).std(ddof=1)+(e[144::144]-e[:-144:144]).std(ddof=1))/3/tot*100
    # zaman: zirveden bu yana geçen süre (gün), zamana göre P95  — ölçekten bağımsız
    t=np.arange(n); last=np.maximum.accumulate(np.where(e>=pk,t,0)); age=(t-last)/144; A95=np.percentile(age,95)
    # düzen: 7 günlük kayan getiri P10 / medyan
    r7=(e[7*144::144]-e[:-7*144:144]); med=np.mean(r7); reg=min(np.percentile(r7,10)/med,1.0) if med>0 else -1e9
    # kâr konsantrasyonu: en iyi %10 hafta / pozitif haftalar
    wk=np.diff(e[::7*144]); pos=np.sort(wk[wk>0])[::-1]; K=pos[:max(1,len(wk)//10)].sum()/pos.sum() if len(pos) else 1
    risk=M+Dt+Sm
    Qt=1/(1+A95/7); Qr=1/(2-reg); Qk=1-K/2
    return dict(R=R,M=M,Dt=Dt,Sm=Sm,A95=A95,reg=reg,K=K,Calmar=R/M,SC3=R/risk,SC4=R/risk*Qt**0.5*Qr*Qk)
c=comp(LEG.T@NEW