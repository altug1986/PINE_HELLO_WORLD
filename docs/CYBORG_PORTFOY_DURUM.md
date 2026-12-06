# CYBORG PORTFÖY — GÜNCEL DURUM, YAPI VE YÖNTEM
Sürüm: 2026-12-06 15:50 TR · Hazırlayan: Claude (Altuğ ile çalışma oturumu)
Ham link: https://raw.githubusercontent.com/altug1986/PINE_HELLO_WORLD/main/docs/CYBORG_PORTFOY_DURUM.md
Önce oku: `docs/ALTUG_BAGLAM.md` (kişi, iletişim usulü, kırmızı çizgiler). Bu dosya canlı portföyün teknik durumudur.

> Bu depo herkese açık. Canlı Wunder bot kodları (EXIT-ALL/ENTER-… yorum dizileri) ve canlı Pine dosyaları buraya **konmaz**. Pine kodları kullanıcıdadır.

---

## 1. Özet (6 Ara 2026)
- **Canlı portföy:** CYBORG 4300 — 20 kol, efektif nominal **4.299 USDT**, sabit nominal, bileşik yok. Binance USDT-M, WunderTrading.
- **Regülatör:** `CYBORG/regulator/CYBORG_4300_KOL_REGULATOR_20261206_ZECTP.html` (tek dosya, gömülü veri; tarayıcıda açılır). Veri: `CYBORG/regulator/data_63.json`.
- **Veri aralığı:** 8 May 2023 00:00 TR → **6 Ara 2026 03:00 TR**, 10 dk mark-to-market ızgara.
- **Portföy metrikleri (10 dk MTM):** net **28.203 $** · MaxDD **112,12 $** · DD P95 / P98 / P99 **54,33 / 68,06 / 76,13 $** · Calmar **70,19** · SUPER-CALMAR V4 ≈ 10,3 · teminat (DD P99 × 2) **152,3 $** (nominalin %3,5'i).
- **12 ay ileri MaxDD (Monte Carlo blok bootstrap):** P50 110,7 · P90 127,7 · P95 137,5 · P98 150,0 · P99 156,4 $.
- **Son 6 gün (30 Kas 03:00 → 6 Ara 03:00):** yaklaşık +118 $; hafta içi en derin düşüş 3 Ara 15:10 → 4 Ara 16:40. 5 Ara düşüşü model 67 $, canlıda gözlenen ~64 $.

## 2. Canlı kollar ve Wunder ayarları
"PINE" adlı botlarda Wunder tutarı yarım görünür; efektif nominal = Wunder tutarı × 2 (iki bacaklı).

| # | Kol | TF | Sistem / sürüm (son TV export) | Nominal | TP (Wunder instant) | SL | BE | Trailing |
|---|---|---|---|---|---|---|---|---|
| 0 | XMR Path-Lock Ana | 6m | V4.1 LIQ (00e9b) | 119 | +%1,5 → %10 | %4 | – | %8 / %1 |
| 1 | XMR Micro 8m Ana | 8m | V11 REV3 (a6a42) | 98 (49×2) | – | %10 | – | – |
| 2 | XMR Micro 8m Partial | 8m | V11 REV3 (a6a42) | 72 (36×2) | – | %2,5 | – | – |
| 3 | XMR MANU REV-22 | 6m | DCA (a749d) | 88 (44×2) | – | %10 | – | – |
| 4 | XMR Short 5m | 5m | V32 (36146) | 80 | – | %5 | – | – |
| 5 | XMR Short 4m R3 (BEAR-TOTAL2) | 4m | R3 (dd8ea) | 78 | – | %8 | – | – |
| 6 | DOGE Long 10m | 10m | **V13 ZAYIF DÖNEM TEYİT (04ad3)** | 262 (131×2) | **+%1,5 → %30** | %17 | – | %4 / %0,5 |
| 7 | DOGE 3m çift yön | 3m | V66 (41f26) | 238 | +%1,5 → %40 | %10 | – | – |
| 8 | BTCDOM 3m | 3m | V4.7M (e55e2) | 634 (317×2) | +%2 → %5, +%5 → %45 | %10 | – | – |
| 9 | LTC Trinity | 3m | V10.10-H13S-SA2 (6cf35) | 450 | +%5 → %30 | %10 | – | – |
| 10 | LTC Polaris | 3m | SENTRON POLARIS V2.11.0 (ba596) | 255 | – | %10 | – | – |
| 11 | ETC Smart Swing | 3m | V16.9 TAIL SHOCK GUARD (573e9) | 298 | +%1,5 → %40 | %10 | %7 → %1 | %3 / %0,2 |
| 12 | ADA Swing Trend | 5m | (36b7c) | 240 | +%8 → %10 | %7 | %10 → %3 | %8 / %0,2 |
| 13 | XMR Short 2m REV10 (BEAR-SNIPER) | 2m | REV10 (c8c97) | 230 | – | %2,7 | – | – |
| 14 | PEPE 5m | 5m | **V11.7 R2 Sharpe+R² (6ce35)** | 283 | – | %15 | – | %6,5 / %0,15 |
| 15 | BAT 5m | 5m | V7.2 / WHALE-SYNC (7e7d6) | 200 | – | %15 | – | – |
| 16 | DOGE V7 SERİ 5m Short | 5m | (42037) | 298 | +%2 → %10 | %10 | – | – |
| 17 | ZEC 1m | 1m | **ZEC-R3S (bc10b)** | 145 | **+%10 → %5, +%20 → %5, +%30 → %10** | %15 | – | – |
| 18 | XMR 10m Trend | 10m | V2.1.3 (68011) | 126 | – | %10 | – | – |
| 19 | SUSHI 3m | 3m | V2.13-PF-CONSENSUS (b8eb1) | 105 | – | %20 | – | – |

Limit giriş: XMR Trend %0,05; diğerleri %0,001 / 200 dk (1 dk replay ile modellenir).

## 3. 6 Aralık kararları
| Konu | Karar | Neden (10 dk MTM, 2023-05 → 6 Ara) |
|---|---|---|
| PEPE | V11.7 → **R2 (Sharpe+R²)** | Aynı trailing ile R², Sharpe, Ulcer, DD P95/P99 iyi; net −%2,4. Portföy P99 81,2 → 77,7. |
| DOGE Long 10m | V13 → **ZAYIF DÖNEM TEYİT 04ad3**, kod değişmeden | TV 2020→28 Kas net 10.175 → 10.641, PF 3,15 → 3,33, 14 altı aylık bloğun 13'ünde ≥ baz. |
| DOGE Long Wunder | TP **+%1,5 → %30** (eski +%2 → %10), trailing 4/0,5, SL 17 | Portföy MaxDD 117,3 → 113,6, P95/P99 iyileşir; kol P99 147 → 123. Komşu %25/%40 aynı. |
| ZEC Wunder | **+%10 → %5, +%20 → %5, +%30 → %10**, SL 15 | Portföy P95/P98/P99 −0,5/−0,8/−1,5, MaxDD −1,5, Calmar +0,6; net −132 $. |
| Exportlar | BTCDOM e55e2, Trinity 6cf35, Polaris ba596, ZEC bc10b, Micro a6a42, ETC 573e9 ile 30 Kas → 6 Ara uzatıldı | Polaris tahmini −30 $ → gerçek +92 $. |

## 4. Reddedilen fikirler (tekrar deneme)
- **ZEC:** Wunder trailing (%3–25 başlangıç) — her yıl kâr keser; kâr kilidi + tekrar giriş, %20/%30'da tam kapat + geri çekilmede gir, %1 + RSI50 tekrar giriş, ikili tepe çıkışı — hepsi ZEC'in trend koşusunu keser; ZEC net −%6…−%35, ZEC Calmar düşer. Kademeli küçük kâr al tek kalıcı çözüm.
- **ZEC "döndüğü kâr seviyesi":** yok. Her seviyeye (+%5…+%40) ulaşan işlemler ortalamada o seviyenin üstünde kapanır; kısmi kâr al getiri değil yalnız risk sigortasıdır.
- **DOGE 3m:** Wunder trailing — kârın uzun koşularını keser, Calmar ve Sharpe düşer.
- **DOGE V13 REV-TF1/TF2** (hedef uzatılınca ikinci emir yok / aşağıdan ekleme yok): TV'de bazın altına düşer; targetFarther ek emirleri 90 işlemde +460 $.
- **DOGE V13 SL daraltma** (%15/12/10): kâr düşer, kuyruk riski artar.
- **DOGE V13 mikro filtre** (OI, balina, kalabalık L/S, taker, BTC/DOGE getiri ve oynaklık, 18 ölçü × 10 dilim): hiçbir uç dilim iki yarıda da zararlı değil; yüksek ters gidişli girişler en kârlıları.
- **DOGE Long Wunder trailing'i tamamen kaldırma:** kol net ×2, ama portföy DD P95/P99 bozulur; kullanıcı önceliği DD dağılımı → seçilmedi.

## 5. Veri yapısı (`data_NN.json`)
- `t0` = 8 May 2023 00:00 TR (ms), 10 dk ızgara, `L` = nokta sayısı (data_63: 188.371).
- `b64` = gzip + base64, int32 fark matrisi (`rows × L`), `scale` = 1e-5. Kümülatif toplam × scale = **1 USDT nominal başına** K/Z eğrisi (MTM, açık pozisyon dahil). Portföy = Σ satır × nominal.
- `kol` = kol meta (ad, nominal, yön, kaynak etiketi, Wunder ayarı metni, uzatma kaynağı).
- `wi/wl/wiso` = ISO hafta sınır indeksleri/etiketleri (son kısmi hafta dahil), `mi/ml` = ay sınırları.
- Okuma (Python):
```python
import json,base64,gzip,numpy as np
J=json.load(open('data_63.json')); L=J['L']
S=np.cumsum(np.frombuffer(gzip.decompress(base64.b64decode(J['b64'])),dtype='<i4').reshape(J['rows'],L).astype(np.int64),axis=1)*J['scale']
N=np.array([119,98,72,88,80,78,262,238,634,450,255,298,240,230,283,200,298,145,126,105.])
P=(S[:20]*N[:,None]).sum(0)   # portföy USDT eğrisi
```

## 6. Yöntem
1. **Katman A — işlem kaynağı:** her kol için TV Strategy Tester export'u (xlsx/csv, `İşlemler` sayfası). Export yoksa çevrimdışı PineTS motoru (`tools`/`scripts` altındaki backtester), sonra TV ile doğrulama.
2. **Wunder replay** (`CYBORG/engine/replay_wunder.py`): TV işlemleri 1 dk OHLC üzerinde Wunder instant kurallarıyla yeniden oynatılır — `rule = (ad, SL%, [(TP%, oran)...], BE(arm%, kilit%), trailing(arm%, sapma%))`. SL/TP/BE/trailing girişten itibaren 1 dk barlarda; gap'te açılış fiyatı. TP oranları başlangıç pozisyonunun yüzdesi; kalan TV çıkışında kapanır. Limit giriş ayrıca 1 dk replay ile.
3. **MTM:** 10 dk ızgara, açık pozisyon fiyatla değerlenir; tüm risk metrikleri bu eğriden (kapanmış işlemden değil).
4. **Uzatma (splice):** yeni export tüm geçmişle yeniden oynatılır; eski satır korunur, yalnız kesim noktasından (30 Kas 03:00) sonraki artış eklenir. Önce Kasım pencereleri (5/17/24 Kas → 30 Kas) eski satırla kıyaslanır; tutmuyorsa nedeni raporlanır.
5. **Ayar değişikliği etkisi:** aynı export'un iki replay'i arasındaki fark (yeni − eski kural) mevcut satıra eklenir; böylece limit giriş vb. katmanlar korunur.
6. **Metrikler:** net; MaxDD; DD dağılımı P95/P98/P99 (10 dk sualtı serisi); Calmar = yıllık net / MaxDD; Sharpe/Sortino (günlük); Ulcer; R²; haftalık CV, pozitif hafta; 6 aylık bloklar; Monte Carlo (işlem bootstrap ve 12 ay blok bootstrap). SUPER-CALMAR V4 (`CYBORG/engine/sc4.py`): getiri / (MaxDD + kayan 30 gün DD kuyruğu + kısa vade sapma) × zaman, düzen ve yoğunlaşma çarpanları.
7. **Kabul kuralları:** revizyon bazdan ≥ %6 daha kârlı **ve** metrikleri iyi; MaxDD ve Calmar kırmızı çizgi; DD P95/P99 MaxDD'den önemli; komşu parametrelerde plato; son haftayı çıkarınca da geçerli; tarihe özel filtre yok.

## 7. Bilinen sınırlar / açık işler
- **BTCDOM 5 Ara gün içi fiyat yolu** düz (Binance 1 dk henüz yayımlanmadı; Gate'te BTCDOM yok). Çıkışlar TV fiyatıyla doğru. Veri gelince 5 Ara düşüşü yeniden hesaplanacak.
- **Başlangıç tarihine bağlı sistemler:** XMR Micro (CALMAR20D), ETC (DD20) son 20 günün performansına bakar; tüm geçmiş export'u canlı satırdan Kasım ortasında sapabilir. Micro için 3 Ağu 2026 başlangıçlı export canlıyla tutar; doğrulama için o pencere kullanılmalı.
- 5 Ara için ZEC/DOGE/PEPE vb. fiyatlar Gate.io 1 dk (Binance ile fark < %0,2).
- Wunder replay, Wunder'ın canlı motoruyla birebir doğrulanmadı; ZEC için TV'de görsel instant TP işaretli Pine kullanıcıda (terminal karşılaştırması için).

## 8. Depo dosya haritası (bu kayıt)
- `docs/CYBORG_PORTFOY_DURUM.md` — bu dosya.
- `CYBORG/regulator/CYBORG_4300_KOL_REGULATOR_20261206_ZECTP.html` — etkileşimli regülatör (nominal kaydırıcıları, haftalık/aylık harita, DD dağılımı, risk karnesi, son 20/50/90/300 gün).
- `CYBORG/regulator/data_63.json` — regülatör verisi.
- `CYBORG/engine/replay_wunder.py` — Wunder instant replay motoru (kaynak).
- `CYBORG/engine/ext_pipeline.py` — export ile uzatma (splice) ve limit giriş hattı.
- `CYBORG/engine/sc4.py` — SUPER-CALMAR V4.
