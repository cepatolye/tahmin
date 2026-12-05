"""TimesFM geri testi: model ertesi mumların yönünü ne sıklıkla doğru biliyor?

Kullanım: python tahmin.py BTCUSDT 1d 120
          python tahmin.py THYAO.IS 1d 120   (BIST, yfinance üzerinden)
"""
import csv
import json
import os
import sys
import urllib.request

import numpy as np

SEMBOL = sys.argv[1] if len(sys.argv) > 1 else "BTCUSDT"
ARALIK = sys.argv[2] if len(sys.argv) > 2 else "1d"
TEST_GUN = int(sys.argv[3]) if len(sys.argv) > 3 else 120
UFUKLAR = [1, 5]          # 1 mum ve 5 mum sonrası yön
BAGLAM = 512              # modele verilen geçmiş mum sayısı


def veri_cek():
    if SEMBOL.endswith(".IS"):
        import yfinance as yf
        df = yf.download(SEMBOL, period="5y", interval=ARALIK, progress=False, auto_adjust=True)
        return df["Close"].to_numpy().ravel().astype(float)
    url = (f"https://data-api.binance.vision/api/v3/klines?symbol={SEMBOL}"
           f"&interval={ARALIK}&limit=1000")
    with urllib.request.urlopen(url, timeout=30) as r:
        satirlar = json.load(r)
    return np.array([float(s[4]) for s in satirlar[:-1]])  # son (açık) mumu at


def main():
    import timesfm

    kapanis = veri_cek()
    ufuk = max(UFUKLAR)
    if len(kapanis) < BAGLAM // 4 + TEST_GUN + ufuk:
        sys.exit(f"Yetersiz veri: {len(kapanis)} mum")

    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    model.compile(timesfm.ForecastConfig(
        max_context=BAGLAM, max_horizon=64, normalize_inputs=True,
        use_continuous_quantile_head=True, infer_is_positive=True,
        fix_quantile_crossing=True))

    # Her test noktası t için: t'ye kadarki kapanışlar -> sonraki 'ufuk' mum tahmini
    noktalar = list(range(len(kapanis) - TEST_GUN - ufuk, len(kapanis) - ufuk))
    girdiler = [kapanis[max(0, t + 1 - BAGLAM): t + 1] for t in noktalar]
    tahmin, _ = model.forecast(horizon=ufuk, inputs=girdiler)

    os.makedirs("sonuc", exist_ok=True)
    dosya = f"sonuc/{SEMBOL}_{ARALIK}.csv"
    ozet = []
    with open(dosya, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_index", "kapanis"] + [f"tahmin_{h}" for h in UFUKLAR] + [f"gercek_{h}" for h in UFUKLAR])
        for i, t in enumerate(noktalar):
            w.writerow([t, kapanis[t]] + [round(float(tahmin[i][h - 1]), 6) for h in UFUKLAR]
                       + [kapanis[t + h] for h in UFUKLAR])

    for h in UFUKLAR:
        tahmin_yon = np.array([np.sign(tahmin[i][h - 1] - kapanis[t]) for i, t in enumerate(noktalar)])
        gercek_yon = np.array([np.sign(kapanis[t + h] - kapanis[t]) for t in noktalar])
        isabet = float(np.mean(tahmin_yon == gercek_yon))
        hep_yukari = float(np.mean(gercek_yon > 0))     # "her zaman yükselir" de kıyas
        taban = max(hep_yukari, 1 - hep_yukari)
        ozet.append(f"| {h} mum | %{isabet*100:.1f} | %{taban*100:.1f} | "
                    f"{'✅ geçti' if isabet >= 0.55 and isabet > taban else '❌ kenar yok'} |")

    rapor = (f"## TimesFM geri testi — {SEMBOL} {ARALIK}, son {TEST_GUN} mum\n\n"
             "| Ufuk | TimesFM isabet | Ezber taban | Sonuç |\n|---|---|---|---|\n"
             + "\n".join(ozet)
             + "\n\nEzber taban: hep aynı yönü tahmin eden aptal kural. "
               "TimesFM bunu ve %55'i geçmiyorsa sinyale bağlanmaz.\n")
    print(rapor)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(rapor)


if __name__ == "__main__":
    main()
