#!/usr/bin/env python3
"""One-time, additive Binance USD-M archive completion; no synthetic fills."""
import csv, gzip, io, json, math, hashlib, os, time, zipfile, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
from datetime import datetime, date, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT = Path("data")
OUT = ROOT / "derivatives_20261201"
END = date(2026,11,30)
BASE = "https://data.binance.vision/data/futures/um"
BTC_START = date(2020,9,10)
UTC = timezone.utc
STEP = 300_000
RAW_NAMES = ["sum_open_interest","sum_open_interest_value","count_toptrader_long_short_ratio","sum_toptrader_long_short_ratio","count_long_short_ratio","sum_taker_long_short_vol_ratio"]
OUT_NAMES = ["open_interest_qty","open_interest_usdt","top_trader_accounts_ls","top_trader_positions_ls","global_accounts_ls","taker_buy_sell_ratio"]
TS_COLS = ["archive_create_time_utc_RAW","raw_timestamp_ms","source_timestamp_policy","source"]
def iso_ms(t): return datetime.fromtimestamp(t/1000,UTC).isoformat(timespec="seconds").replace("+00:00","Z")
def dt_ms(s):
    return int(datetime.fromisoformat(s.replace("Z","+00:00")).replace(tzinfo=UTC).timestamp()*1000)
def midnight(d): return int(datetime.combine(d,datetime.min.time(),UTC).timestamp()*1000)
def days(a,b):
    return [a+timedelta(days=i) for i in range((b-a).days+1)] if a<=b else []
def months(a,b):
    out=[]; d=a.replace(day=1)
    while d<=b:
        out.append(d); d=(d.replace(day=28)+timedelta(days=4)).replace(day=1)
    return out
def next_month(d): return (d.replace(day=28)+timedelta(days=4)).replace(day=1)
def good(v, i):
    try:
        n=Decimal(v)
        return n.is_finite() and (n>=0 if i==5 else n>0)
    except (InvalidOperation,TypeError,ValueError): return False
def val(v,i): return v if good(v,i) else ""
def fetch(url):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"CYBORG archival data research"}),timeout=45) as f:
                data=f.read()
            with zipfile.ZipFile(io.BytesIO(data)) as z: raw=z.read(z.namelist()[0]).decode("utf-8-sig")
            return "OK",raw,hashlib.sha256(data).hexdigest()
        except urllib.error.HTTPError as e:
            if e.code==404: return "HTTP_404","", ""
            err=f"HTTP_{e.code}"
        except Exception as e: err=type(e).__name__
        if attempt<2: time.sleep(1+2*attempt)
    return err,"",""
def write_json(p,d):
    p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def csvout(path,header):
    f=gzip.open(path,"wt",encoding="utf-8",newline="") if str(path).endswith(".gz") else open(path,"w",encoding="utf-8",newline="")
    w=csv.writer(f);w.writerow(header);return f,w
def write_manifest(path,header,rows):
    f,w=csvout(path,header)
    with f: w.writerows(rows)
def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda:f.read(1024*1024),b""): h.update(c)
    return h.hexdigest()
def gap_stats(keys,step=STEP):
    keys=sorted(keys); gaps=[]
    for a,b in zip(keys,keys[1:]):
        if b-a>step: gaps.append([iso_ms(a+step),iso_ms(b-step),(b-a)//step-1])
    return {"gap_ranges":len(gaps),"missing_internal_bars":sum(x[2] for x in gaps)},gaps
def metrics_btc():
    print("BTC METRICS: ingest original source labels",flush=True)
    data={}; counters=Counter(); provenance=Counter()
    fresh_raw = os.getenv("CYBORG_FORCE_RAW") == "1"
    if fresh_raw: print("Direct source rebuild: no legacy or patch import",flush=True)
    # Use only explicit source/raw timestamps from normalized historical archive; no guessed shifts.
    def add(row,src,policy,ts,prefer):
        try:
            t=dt_ms(ts)
            if t%STEP or not midnight(BTC_START)<=t<midnight(END+timedelta(days=1)):
                counters["unaligned_or_outside"]+=1;return
        except Exception: counters["invalid_timestamp"]+=1; return
        if row.get("symbol") not in (None,"","BTCUSDT"): counters["wrong_symbol"]+=1; return
        v=tuple(val(str(row.get(k,row.get(n,"")) or ""),i) for i,(k,n) in enumerate(zip(RAW_NAMES,OUT_NAMES)))
        if t in data:
            old,osrc,opol=data[t];counters["overlap_rows"]+=1
            if any(a and b and Decimal(a)!=Decimal(b) for a,b in zip(old,v)): counters["conflicting_overlap"]+=1
            if prefer:
                merged=tuple(b or a for a,b in zip(old,v));data[t]=(merged,src+("|"+osrc if any(a and not b for a,b in zip(old,v)) else ""),policy)
            else:
                merged=tuple(a or b for a,b in zip(old,v));data[t]=(merged,osrc+("|"+src if any(b and not a for a,b in zip(old,v)) else ""),opol)
        else:data[t]=(v,src,policy)
    original=ROOT/"BTCUSDT_OI_5m_UTC_20200910_THROUGH_20261119.csv.gz"
    if original.exists() and not fresh_raw:
        with gzip.open(original,"rt",encoding="utf-8-sig",newline="") as f:
            reader=csv.DictReader(f);print("BTC original columns:",reader.fieldnames,flush=True)
            for r in reader:
                ts=r.get("source_create_time_utc") or r.get("archive_create_time_utc_RAW") or r.get("create_time")
                if not ts: counters["legacy_no_raw_time"]+=1;continue
                add(r,"legacy:"+original.name,r.get("timestamp_policy","legacy_raw_label"),ts,False)
    else: print("Original missing; source redownload required",flush=True)
    patches=[ROOT/"patch2911/metrics/BTCUSDT_metrics_5m_20260501_20261128.csv.gz",ROOT/"patch3011/BTCUSDT_metrics.csv.gz"]
    for p in patches:
        if fresh_raw or not p.exists(): continue
        with gzip.open(p,"rt",encoding="utf-8-sig",newline="") as f:
            for r in csv.DictReader(f):add(r,"raw_patch:"+p.name,"RAW_SOURCE_LABEL",r.get("create_time",""),True)
    # Source download every incomplete day; preserve existing valid values if older file no longer exists.
    coverage=defaultdict(lambda:[0,0])
    for t,(v,_,_) in data.items():
        day=datetime.fromtimestamp(t/1000,UTC).date()
        coverage[day][0]+=1;coverage[day][1]+=int(all(v))
    todo=[d for d in days(BTC_START,END) if coverage[d]!=[288,288]]
    print("BTC baseline",len(data),"dates to supplement",len(todo),flush=True)
    def dl(d):
        url=f"{BASE}/daily/metrics/BTCUSDT/BTCUSDT-metrics-{d}.zip"
        status,raw,sha=fetch(url)
        return d,status,raw,sha
    manifest=[]
    with ThreadPoolExecutor(max_workers=20) as ex:
        for d,status,raw,sha in ex.map(dl,todo):
            n=0
            if status=="OK":
                reader=csv.DictReader(io.StringIO(raw))
                for r in reader:
                    add(r,"BINANCE_VISION:"+str(d),"RAW_SOURCE_LABEL",r.get("create_time",""),True);n+=1
                if n==0: status="EMPTY"
            manifest.append([str(d),status,n,sha])
            if len(manifest)%100==0: print("BTC metrics",len(manifest),"/",len(todo),flush=True)
    write_manifest(OUT/"BTCUSDT_METRICS_DOWNLOAD_MANIFEST.csv",["source_day_utc","status","input_rows","zip_sha256"],manifest)
    if not data: raise RuntimeError("No BTC metrics data")
    report={"symbol":"BTCUSDT","market":"USD-M perpetual","interval":"5m","requested_start":str(BTC_START),"requested_end":str(END),
        "timestamp_warning":"Original Binance archive create_time RAW. No guessed timestamp normalization or forward fill; validate point-in-time availability against API before using on bar close. Older source policy retained.",
        "source_mode":"DIRECT_BINANCE_VISION_ONLY" if fresh_raw else "LEGACY_PLUS_SOURCE_BACKFILL",
        "counts":dict(counters),"download_days":dict(Counter(r[1] for r in manifest)),
        "row_count":len(data),"first_raw_utc":iso_ms(min(data)),"last_raw_utc":iso_ms(max(data)),"fields":{}}
    keys=sorted(data)
    report["row_gaps"],gaps=gap_stats(keys)
    write_manifest(OUT/"BTCUSDT_METRICS_MISSING_5m_RANGES.csv",["first_missing_raw_utc","last_missing_raw_utc","missing_bars"],gaps)
    f,w=csvout(OUT/"BTCUSDT_METRICS_5m_UTC_RAW_20200910_20261130.csv.gz",TS_COLS+OUT_NAMES)
    with f:
        for t in keys:
            v,src,pol=data[t];w.writerow([iso_ms(t),t,pol,src,*v]); provenance[src.split(":")[0]]+=1
    report["source_group_counts"]=dict(provenance)
    for i,name in enumerate(OUT_NAMES):
        valid=[t for t in keys if data[t][0][i]]
        stat,fgaps=gap_stats(valid)
        report["fields"][name]={"valid":len(valid),"missing_or_invalid":len(keys)-len(valid),"valid_pct_of_observed":round(100*len(valid)/len(keys),5),"first_raw_utc":iso_ms(valid[0]) if valid else None,"last_raw_utc":iso_ms(valid[-1]) if valid else None,**stat}
        write_manifest(OUT/f"BTCUSDT_{name}_MISSING_5m_RANGES.csv",["first_missing_raw_utc","last_missing_raw_utc","missing_bars"],fgaps)
    for interval in (5,10):
        f,w=csvout(OUT/f"BTCUSDT_OI_{interval}m_UTC_RAW_20200910_20261130.csv.gz",TS_COLS+OUT_NAMES[:2])
        with f:
            for t in keys:
                if t%(interval*60000)==0:
                    v,src,pol=data[t];w.writerow([iso_ms(t),t,pol,src,*v[:2]])
    for i,lab in ((2,"ACCOUNTS"),(3,"POSITIONS")):
        f,w=csvout(OUT/f"BTCUSDT_TOP_TRADER_{lab}_5m_UTC_RAW_20200910_20261130.csv.gz",TS_COLS+[OUT_NAMES[i]])
        with f:
            for t in keys:
                v,src,pol=data[t];w.writerow([iso_ms(t),t,pol,src,v[i]])
    write_json(OUT/"BTCUSDT_METRICS_AUDIT.json",report);print(json.dumps(report,ensure_ascii=False),flush=True)

def taker(symbol,start):
    print("TAKER",symbol,flush=True)
    manifest=[]; counts=Counter(); sources=Counter(); annual={}; gaps=[]; timestamps=[]
    # November 30 official API input, only used if archive day is unavailable; dedup on open timestamp.
    input_patch=OUT/"inputs/BINANCE_FAPI_5m_KLINES_20261130.csv"
    patch=[]
    if input_patch.exists():
        with input_patch.open(newline="") as f:
            for r in csv.reader(f):
                if r and r[0]==symbol: patch.append(r[1:])
    for month in months(start,END):
        last=min(next_month(month)-timedelta(days=1),END)
        first=max(month,start)
        monthly_url=f"{BASE}/monthly/klines/{symbol}/5m/{symbol}-5m-{month:%Y-%m}.zip"
        data={}
        def add_rows(rows,source):
            n=0
            for p in rows:
                if not p or not p[0].isdigit():continue
                try:
                    t=int(p[0]);ct=int(p[6])
                    if not midnight(first)<=t<midnight(last+timedelta(days=1)):continue
                    if t%STEP or ct!=t+STEP-1: raise ValueError("misaligned time")
                    o,h,l,c,total,qtotal,buy,bq=(Decimal(p[i]) for i in (1,2,3,4,5,7,9,10))
                    if not all(x.is_finite() for x in (o,h,l,c,total,qtotal,buy,bq)): raise ValueError("nan")
                    if min(o,h,l,c)<=0 or h<max(o,l,c) or l>min(o,h,c) or not (0<=buy<=total and 0<=bq<=qtotal):raise ValueError("OHLC/volume")
                    v=(p[4],p[5],p[7],p[9],p[10],str(total-buy),str(qtotal-bq),str(buy/total) if total else "",str(buy/(total-buy)) if total>buy else "",str(2*buy-total),str(2*bq-qtotal))
                    if t in data:
                        counts["duplicates"]+=1
                        if data[t][0]!=v:counts["conflicts"]+=1
                        continue
                    data[t]=(v,source);n+=1
                except Exception: counts["invalid_rows"]+=1
            return n
        status,raw,sha=fetch(monthly_url)
        n=add_rows(csv.reader(io.StringIO(raw)),"BINANCE_VISION_MONTHLY") if status=="OK" else 0
        manifest.append([str(month)[:7],"monthly",status,n,sha])
        # Fallback only days with missing bars; daily source may fill unpublished month.
        have=Counter(datetime.fromtimestamp(t/1000,UTC).date() for t in data)
        todo=[d for d in days(first,last) if have[d]<288]
        def dl(d):
            url=f"{BASE}/daily/klines/{symbol}/5m/{symbol}-5m-{d}.zip"
            return d,*fetch(url)
        with ThreadPoolExecutor(max_workers=12) as ex:
            for d,status,raw,sha in ex.map(dl,todo):
                n=add_rows(csv.reader(io.StringIO(raw)),"BINANCE_VISION_DAILY") if status=="OK" else 0
                manifest.append([str(d),"daily",status,n,sha])
        if last==END and patch:
            n=add_rows(patch,"BINANCE_FAPI_20261130")
            manifest.append([str(END),"api_patch","OK",n,""])
        year=month.year
        if year not in annual:
            p=OUT/f"{symbol}_PERP_TAKER_BUY_SELL_5m_{year}_UTC.csv.gz"
            annual[year]=csvout(p,["open_time_utc","open_time_ms","available_from_utc","close_price","total_qty","total_usdt","taker_buy_qty","taker_buy_usdt","taker_sell_qty","taker_sell_usdt","taker_buy_share","buy_sell_ratio","delta_qty","delta_usdt","data_source"])
        f,w=annual[year]
        for t in sorted(data):
            v,source=data[t];w.writerow([iso_ms(t),t,iso_ms(t+STEP),*v,source]);timestamps.append(t);sources[source]+=1
        print(symbol,month,len(data),flush=True)
    for f,w in annual.values():f.close()
    if not timestamps: raise RuntimeError(f"No taker rows: {symbol}")
    gap,gaps=gap_stats(timestamps)
    expected=(midnight(END+timedelta(days=1))-min(timestamps))//STEP
    report={"symbol":symbol,"market":"USD-M perpetual","interval":"5m","requested_start":str(start),"requested_end":str(END),"start_utc":iso_ms(min(timestamps)),"end_open_utc":iso_ms(max(timestamps)),"end_available_from_utc":iso_ms(max(timestamps)+STEP),"rows":len(timestamps),"expected_from_first_observed_to_end":expected,"missing_from_first_observed_to_end":expected-len(timestamps),**gap,"quality":dict(counts),"sources":dict(sources),"source_status":dict(Counter(r[2] for r in manifest)),"method":"Official Binance 5m futures OHLCV kline taker buy volume; sell=total-buy; delta=buy-sell. No fake subdivisions or fills. available_from=open+5m; 1000PEPE qty refers to 1000PEPE contract units."}
    write_json(OUT/f"{symbol}_TAKER_AUDIT.json",report);write_manifest(OUT/f"{symbol}_TAKER_DOWNLOAD_MANIFEST.csv",["period","period_type","status","rows_added","zip_sha256"],manifest)
    write_manifest(OUT/f"{symbol}_TAKER_MISSING_5m_RANGES.csv",["first_missing_open_utc","last_missing_open_utc","missing_bars"],gaps);print(json.dumps(report,ensure_ascii=False),flush=True)

def summary():
    reports={}
    for p in OUT.glob("*_AUDIT.json"): reports[p.name]=json.loads(p.read_text())
    files=[]
    for p in sorted(OUT.glob("*")):
        if p.is_file() and p.name not in ("ARCHIVE_INDEX.json","README.md"):
            files.append({"file":p.name,"bytes":p.stat().st_size,"sha256":digest(p)})
            if p.stat().st_size>=95*1024*1024: raise RuntimeError(f"File over safe GitHub size: {p}")
    write_json(OUT/"ARCHIVE_INDEX.json",{"created_utc":datetime.now(UTC).isoformat(),"reports":reports,"files":files})
    lines=["# CYBORG derivatives archive completion — 2026-12-01","", "Binance USD-M perpetual. Historical BTC metrics + BTC 5m/10m OI, top-trader accounts and positions, BTC/BAT/1000PEPE 5m taker flow, verified BTC funding. Original archives unchanged.","","All missing or invalid observations remain missing; audit counts and manifests are provided. Metrics timestamps are raw archive labels and must be verified for no-lookahead before backtesting; kline taker flow becomes known at bar close. Filenames describe requested end date; audit files report actual coverage.","","## Coverage"]
    for name,r in reports.items():
        lines.append(f"- **{name}**: {r.get('rows',r.get('row_count',''))} observations; {r.get('start_utc',r.get('first_raw_utc',''))} → {r.get('end_open_utc',r.get('end_utc',r.get('last_raw_utc','')))}.")
    lines+=["","## Files"]+[f"- [{x['file']}]({x['file']}) — {x['bytes']:,} bytes" for x in files]
    (OUT/"README.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
if __name__=="__main__":
    import sys
    OUT.mkdir(parents=True,exist_ok=True)
    mode=sys.argv[1] if len(sys.argv)>1 else "all"
    if mode in ("all","metrics"): metrics_btc()
    if mode in ("all","taker"):
        for sym,start in [("BTCUSDT",date(2019,9,1)),("BATUSDT",date(2020,2,1)),("1000PEPEUSDT",date(2023,5,1))]:
            taker(sym,start)
    if mode in ("all","summary"): summary()
