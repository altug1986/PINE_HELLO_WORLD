from pathlib import Path
import csv, json, re
from datetime import datetime, timedelta, timezone
from collections import defaultdict, Counter
from functools import lru_cache
import numpy as np
from openpyxl import load_workbook
from load_ohlc import START as PRICE_START, OUT, MINUTE, SYMBOLS
from rev10 import rev10

TZ = timezone(timedelta(hours=3))
def stamp(v):
    if isinstance(v,str): v = datetime.fromisoformat(v)
    return int(v.replace(tzinfo=TZ).timestamp()*1000)
def iso(v): return datetime.fromtimestamp(v/1000,TZ).isoformat(timespec="minutes")
START = stamp("2023-05-08")
TARGET = stamp("2026-11-16")
END = stamp("2026-11-14 03:00")
STEP = 10*MINUTE
GRID = np.arange(START,END+1,STEP)
SOURCE = {p.stem.rsplit("_",1)[-1]:p for folder in (Path("risk-sources"), Path("upload"), OUT/"extra") for p in folder.glob("*.xlsx")}
with open("CYBORG_4500_REV22_PORTFOY_REGULATORU.html") as handle:
    OLD = json.loads(re.search(r'<script id="source" type="application/json">(.*?)</script>',handle.read(),re.S)[1])
BOOK = {s:np.load(OUT/f"ohlc_{s}.npy",mmap_mode="r") for s in SYMBOLS}
MARK = {s:b[(GRID-PRICE_START)//MINUTE-1,3] for s,b in BOOK.items()}
TICK = {"XMR":.01,"DOGE":.00001,"LTC":.01,"ADA":.0001,"ETC":.001,"BTCDOM":.1,"PEPE":.0000001}

@lru_cache
def export(tag):
    file=load_workbook(SOURCE[tag],read_only=True,data_only=True)
    prop={r[0]:r[1] for r in file['Özellikler'].values if len(r)>1}
    tf=int(prop["Zaman aralığı"].split()[0])
    sym=prop['Sembol'].split(":")[-1].split("USDT")[0].replace("1000","")
    cost=float(prop["Komisyon"])/100
    slip=int(str(prop["Kayma"]).split()[0])
    rows=defaultdict(dict)
    for r in file["İşlemler"].values:
        if not isinstance(r[0],int) or not isinstance(r[2],datetime):
            continue
        if 'girişi' in r[1]: rows[r[0]]["entry"]=r
        if 'çıkışı' in r[1] and str(r[3]).lower() not in ("açık","open"): rows[r[0]]["exit"]=r
    file.close()
    legs=[]
    for ident,row in rows.items():
        e,x=row.get("entry"),row.get("exit")
        if e is None: raise ValueError((tag,ident,row))
        side=1 if str(e[1]).startswith("Uzun") else -1
        et=stamp(e[2])+tf*MINUTE
        xt=stamp(x[2])+tf*MINUTE if x else None
        if xt is not None and xt < et: raise ValueError((tag,ident,row))
        legs.append(dict(entry=et,exit=xt,ep=e[4],xp=x[4] if x else None,side=side,qty=e[5],net=x[7] if x else None,command=x[3] if x else "",id=ident))
    return sorted(legs,key=lambda p:p["entry"]),dict(rate=cost,tf=tf,slip=slip,symbol=sym,range=prop["Geri test aralığı"],filename=SOURCE[tag].name)

def twin_append(major,minor):
    first,mp=export(major)
    final,fp=export(minor)
    def ent(t):return t['entry'],t['side'],t['ep'],round(t['qty'],9)
    def full(t):return (*ent(t),t['exit'],t['xp'],t['net'])
    if (mp["rate"],mp["tf"],mp["slip"])!=(fp["rate"],fp["tf"],fp["slip"]):
        raise ValueError((major,minor))
    cut=min(t["entry"] for t in final)
    last=max(t["entry"] for t in first)
    ref={full(t) for t in first if t['exit'] is not None and t["entry"]>=cut and t['exit']<=last}
    tail={full(t) for t in final if t['exit'] is not None and t["entry"]<=last and t['exit']<=last}
    print('MERGE',major,minor,len(ref),len(tail),len(ref&tail),flush=True)
    if ref!=tail: raise ValueError("Export overlap differs")
    first_short=[t for t in first if t['entry']<cut]
    return first_short+final,{**mp,"range":mp["range"]+" + "+fp["range"],"filename":mp["filename"]+" + "+fp["filename"]}

def validated_tail(major, minor, cut, overlap_begin, minimum):
    historical, mp = export(major)
    recent, rp = export(minor)
    cut, overlap_begin = stamp(cut), stamp(overlap_begin)
    assert (mp["symbol"],mp["tf"],mp["rate"],mp["slip"]) == (rp["symbol"],rp["tf"],rp["rate"],rp["slip"])
    def signatures(legs):
        return {(t["entry"],t["exit"],t['side'],t['ep'],t['xp'],t['qty'],t['net']) for t in legs
                if t["exit"] and overlap_begin<=t["entry"]<cut and t["exit"]<=cut}
    a,b=signatures(historical),signatures(recent)
    assert len(a&b)>=minimum,(major,minor,len(a&b))
    assert all(t["exit"] is not None and t["exit"]<=cut for t in historical if t["entry"]<cut)
    assert all(t["entry"]>=cut or t["exit"] is not None and t["exit"]<=cut for t in recent)
    meta={**mp,"range":mp["range"]+" + "+rp["range"],"filename":mp["filename"]+" + "+rp["filename"],
          "sourceJoin": f"{iso(cut)} · örtüşen dolum {len(a&b)}/{len(a|b)}"}
    print("TAIL", major, minor, meta["sourceJoin"],flush=True)
    return [t for t in historical if t["entry"]<cut]+[t for t in recent if t["entry"]>=cut],meta

JOIN = {
    "025e7+2b8a6":("2026-11-12 03:00","2026-11-02 00:00",12),
    "4ff0e+9f122":("2026-11-12 00:00","2026-10-25 00:00",3),
    "1c25a+6c334":("2026-11-08 03:00","2026-10-25 00:00",4),
    "7052b+52937":("2026-11-08 03:00","2026-10-25 00:00",11),
}

# The panel settings govern which overlays are active. Event prices carry
# export slippage on the recorded path. No extra manual tick is added.
CFG = [
    ("7800d",4,[(1.5,.10),(100,.90)],None,(8,1)),
    ("7800d",2.5,[(1.5,.10),(200,.90)],None,(8,1)),
    ("008eb",10,[],None,None),
    ("008eb",2.5,[],None,None),
    ("db7a8",10,[],None,None),
    ("db7a8",3.2,[],None,None),
    ("025e7+2b8a6",5,[],None,None),
    ("7e332",None,[],None,None),
    ("4ff0e+9f122",10,[(1.5,.40),(100,.60)],None,None),
    ("e966c+f2405",17,[(1.5,.40),(100,.60)],None,None),
    ("2ac50",10,[(1.5,.40),(100,.60)],None,None),
    ("8e0bc",10,[(1.75,.50)],None,None),
    ("11ef4",None,[],None,None),
    ("74041",10,[],None,None),
    ("1c25a+6c334",10,[(1.5,.40),(100,.60)],(7,1),None),
    ("7052b+52937",7,[(8,.10),(100,.90)],(10,3),None),
    ("REV10",None,[],None,None),
    ("57fee",15,[],None,(6.5,.15)),
]

def instant_events(leg, rule, book, limit, gap_fill=True, trail_same_minute=False):
    _,sl,tp,be,tr=rule
    if not (sl or tp or be or tr): return []
    # Export signal bar opens at the logged time. Market orders match its close.
    # Start after that close, and stop before the minute containing the exit fill.
    et, xt = leg['entry'], leg['exit']
    first=(et-PRICE_START)//MINUTE
    last=(min(xt-MINUTE if xt is not None else limit,limit)-PRICE_START)//MINUTE
    if last<=first: return []
    o,h,l,c=book[first:last].T
    if not np.isfinite(o).all():
        raise ValueError(("OHLC missing during a position",leg,iso(PRICE_START+first*MINUTE)))
    side=leg["side"]
    p=leg["ep"]
    best=h if side>0 else l
    worst=l if side>0 else h
    fav=(best/p-1)*100*side
    stopval=np.full(len(o),-np.inf if sl is None else side*p-p*sl/100)
    causes=np.full(len(o),1,dtype=np.int8)
    ids=np.arange(len(o))
    if be:
        hits=np.flatnonzero(fav>=be[0])
        if hits.size:
            lvl=side*p+p*be[1]/100
            good=(ids>hits[0])&(lvl>stopval)
            stopval[good]=lvl
            causes[good]=2
    if tr:
        hits=np.flatnonzero(fav>=tr[0])
        if hits.size:
            peaks=np.maximum.accumulate(side*best)
            prev=peaks if trail_same_minute else np.r_[peaks[0],peaks[:-1]]
            lvl=prev*(1-side*tr[1]/100)
            good=(ids>=hits[0] if trail_same_minute else ids>hits[0])&(lvl>stopval)
            stopval[good]=lvl[good]
            causes[good]=3
    stophit=np.flatnonzero(side*worst<=stopval)
    stopix=stophit[0] if stophit.size else len(o)
    targets=[]
    for threshold,fraction in tp:
        hit=np.flatnonzero(fav>=threshold)
        if hit.size and hit[0]<stopix:
            targets.append((hit[0],fraction,p*(1+side*threshold/100),"TP"))
    if stopix<len(o):
        hit_px=min(side*o[stopix],stopval[stopix]) if gap_fill else stopval[stopix]
        targets.append((stopix,1.,side*hit_px,{1:"SL",2:"BE",3:"TR"}[int(causes[stopix])]))
    return [(PRICE_START+(first+i+1)*MINUTE,f,px,cause) for i,f,px,cause in sorted(targets)]

def resolve_exit(leg,meta,book):
    xt = leg['exit']
    if xt is None or leg['entry'] >= xt or xt > TARGET: return leg
    tf=meta["tf"]
    base=(xt-PRICE_START)//MINUTE
    if base<=tf or base>len(book): return leg
    close=book[base-1,3]
    px=leg['xp']
    tick=TICK[meta["symbol"]]
    if abs(px-close) <= (meta["slip"]+.1)*tick:
        return leg
    values=book[base-tf:base]
    marked=px+leg['side']*meta["slip"]*tick
    hits=np.flatnonzero((values[:,2]-.1*tick<=marked)&(values[:,1]+.1*tick>=marked))
    if not len(hits): return leg
    # Quote can touch several times. Keep the last compatible minute so that
    # a simulated external order is not preempted by an unsupported early exit.
    when=xt-(tf-1-int(hits[-1]))*MINUTE
    if when<leg['entry']: return leg
    return {**leg,'exit':when}

def manu_stop(legs, meta, rule, grid):
    """Stop the whole MANU sleeve at the open size's average, then wait for source flat."""
    book=BOOK[meta["symbol"]]
    relevant=[resolve_exit(x,meta,book) for x in legs
              if x['entry']<=grid[-1] and (x['exit'] is None or x['exit']>=grid[0])]
    grouped=[]
    until=0
    for leg in relevant:
        if not grouped or leg["entry"]>=until:
            grouped.append([])
            until=0
        grouped[-1].append(leg)
        until=max(until, leg["exit"] or grid[-1]+MINUTE)
    out=[]
    stopped_entries=0
    for group in grouped:
        events=sorted(set([l["entry"] for l in group]+
                          [l["exit"] for l in group if l["exit"] and l["exit"]<=grid[-1]]+
                          [grid[-1]]))
        forced=None
        for a,b in zip(events,events[1:]):
            active=[l for l in group if l["entry"]<=a and (l["exit"] is None or l["exit"]>a)]
            if not active: continue
            avg=sum(l['qty']*l['ep'] for l in active)/sum(l['qty'] for l in active)
            sample={**active[0],"entry":a,"exit":b if any(l["exit"]==b for l in active) else None,"ep":avg}
            event=instant_events(sample,rule,book,b)
            if event:
                forced=event[0]
                break
        for leg in group:
            if forced is not None and leg["entry"]>=forced[0]:
                stopped_entries+=1
                continue
            out.append({**leg,"fixed_timing":True,
                        "forced":forced if forced is not None and (leg['exit'] is None or leg['exit']>forced[0]) else None})
    return out,stopped_entries

def value(legs, meta, rule, grid=GRID, include_log=False, gap_overrides=True):
    sym=meta["symbol"]
    book=BOOK[sym]
    mark=book[(grid-PRICE_START)//MINUTE-1,3]
    cash=np.zeros(len(grid)+1)
    hold=np.zeros(len(grid)+1)
    basis=np.zeros(len(grid)+1)
    end=grid[-1]
    tally=Counter()
    ledger=[]
    if rule[0]=="db7a8" and rule[1]:
        legs,tally["cancel_dca"]=manu_stop(legs,meta,rule,grid)
    for source in legs:
        if source['entry']>end or (source['exit'] is not None and source['exit']<grid[0]):
            continue
        leg=resolve_exit(source,meta,book) if rule[0]!="REV10" and not source.get("fixed_timing") else source
        if leg["exit"] is not None and leg["exit"]<grid[0]: continue
        at=np.searchsorted(grid,leg['entry'],side='left')
        if at>=len(grid): continue
        qty=leg["qty"]/500
        ep=leg["ep"]
        side=leg["side"]
        fee=meta["rate"]
        event=([leg["forced"]] if leg["forced"] is not None else []) if leg.get("fixed_timing") else instant_events(leg,rule,book,end,gap_fill=gap_overrides)
        remain=1.
        tally['legs']+=1
        for ts,part,px,why in event+[(leg["exit"],1.,leg["xp"],"TV")]:
            if remain<=1e-10: break
            f=min(part,remain)
            endix=np.searchsorted(grid,ts,side='left') if ts is not None and ts<=end else len(grid)
            if endix>at:
                hold[at]+=f*qty*side
                hold[endix]-=f*qty*side
                entry_basis=-f*qty*(side+fee)*ep
                basis[at]+=entry_basis
                basis[endix]-=entry_basis
            if endix<len(grid):
                final=((px-ep)*qty*side-(ep+px)*qty*fee) if why!="TV" or leg['net'] is None else leg['net']/500
                cash[endix]+=f*final
                tally[why]+=1
                if include_log: ledger.append([leg["id"],iso(leg["entry"]),iso(ts),side,ep,px,qty*500*f,why,f*final])
            remain-=f
    realized=np.cumsum(cash[:-1])
    floating=np.cumsum(hold[:-1])*mark+np.cumsum(basis[:-1])
    out=realized+floating
    if not np.isfinite(out).all(): raise ValueError("Non-finite equity")
    return out-out[0],tally,ledger

def main():
    prices=BOOK["XMR"]
    first=np.flatnonzero(np.isfinite(prices[:,0]))[0]
    first += first%2
    local=rev10(prices[first:],PRICE_START+first*MINUTE,TARGET,2)
    alt=rev10(prices[first:],PRICE_START+first*MINUTE,TARGET,1)
    xmeta=dict(rate=.0004,tf=2,slip=1,symbol="XMR",filename="XMR_SHORT_2M_REV10_WUNDER_SOCKET.pine",range=f"{iso(PRICE_START+first*MINUTE)} – {iso(TARGET)}")
    print("REV10",sum(t["exit"] is not None and START<t["exit"]<=TARGET for t in local),sum(t["exit"] is not None and START<t["exit"]<=TARGET for t in alt),flush=True)
    assert sum(s["n"] for s in OLD['systems'])==4500
    columns=[]; reference=[]; support=[]; overlay=[]; ledger_rows=[]
    for i,(plan,rule) in enumerate(zip(OLD["systems"],CFG,strict=True)):
        tag=rule[0]
        if tag=="REV10":
            legs,meta=local,xmeta
        elif "+" in tag:
            legs,meta=validated_tail(*tag.split("+"),*JOIN[tag]) if tag in JOIN else twin_append(*tag.split("+"))
        else:
            legs,meta=export(tag)
        result,counts,ledger=value(legs,meta,rule,include_log=True)
        vanilla,_,_=value(legs,meta,(tag,None,[],None,None))
        if tag=="REV10":
            ref,_,_=value(alt,meta,rule)
        else:
            ref=vanilla
        columns.append(result)
        reference.append(ref)
        overlay.append(vanilla)
        ledger_rows.extend([[i+1,*r] for r in ledger])
        old_week_end=np.array([stamp(pair[1])+86400000 for pair in OLD['weeks']])
        valid=old_week_end<=END
        weekly=np.diff(np.r_[0.,result[np.searchsorted(GRID,old_week_end[valid])]])
        prior=np.array(plan['values'])[valid]
        rmse=np.sqrt(np.mean(((weekly-prior)*plan['n'])**2))
        corr=np.corrcoef(weekly,prior)[0,1]
        row={**{k:v for k,v in plan.items() if k!='values'},**meta,"tag":tag,"counts":dict(counts),"weekCorr":round(float(corr),4),"weekRMSE":round(float(rmse),4),"weekNet":round(float(weekly.sum()*plan['n']),4),"oldWeekNet":round(float(prior.sum()*plan['n']),4)}
        support.append(row)
        print(i+1,tag,plan['n'],round(result[-1]*plan['n'],2),round(vanilla[-1]*plan['n'],2),dict(counts),row['weekCorr'],row['weekRMSE'],row['oldWeekNet'],flush=True)
    np.savez_compressed(OUT/'mtm.npz',time=GRID,mtm=columns,rev10_alt=reference[16],no_instant=overlay)
    (OUT/'mtm-metadata.json').write_text(json.dumps(support,ensure_ascii=False,indent=2))
    with open(OUT/'replay_ledger.csv','w',newline='') as fp:
        out=csv.writer(fp)
        out.writerow(["sleeve","trade_id","entry_TR","exit_TR","direction","entry_price","exit_price","source_amount","exit_type","PnL_per_1_USDT"])
        out.writerows(ledger_rows)
if __name__=="__main__":
    main()
