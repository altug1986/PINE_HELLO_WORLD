# TOTAL_PROXY 5m (CRYPTOCAP:TOTAL benzeri; TradingView verisi DEGILDIR)
Tanim: ilk 125 coin toplami, cap = fiyat x dolasimdaki arz. Birim: milyon USD. Zaman: UTC, bar acilisi (ms).
- open/high/low/close: 1 dk orneklerinden 5 dk. high_max/low_min: coin uclari ayni anda olsaydi (dis sinir).
- D gununun arzi ve listesi yalniz D-1 ve oncesinden (gelecege bakmaz). Stabiller sabit, 1 dk fiyati olmayan kucukler alt-sepetle hareket eder.
- Kaynak: Binance 1m (spot, yoksa perp); gunluk cap: Coin Metrics community data, CC BY-NC 4.0 (https://github.com/coinmetrics/data).
- Uretim: scripts/total_proxy.py, akis: .github/workflows/total_proxy.yml. Denetim: LOG.txt
- Gun basi arz/liste degisimi o gunun icine dogrusal yayilir; yapay sicrama yoktur.
