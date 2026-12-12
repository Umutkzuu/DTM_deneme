# DTM_deneme — Mars İniş Bölgesi Tehlike Sınıflandırması (Hibrit Kuantum-Klasik)

HiRISE sayısal arazi modellerinden (DTM) Mars yüzeyindeki 64×64 piksellik bölgeleri **Safe** (güvenli) ya da **Hazard** (tehlikeli) olarak etiketleyen ve bu etiketleri **CNN + 4 kübitlik varyasyonel kuantum devresi** içeren hibrit bir modelle öğrenen deneme notebook'u.

Bu çalışma, *Kuantum Makine Öğrenmesi ile otonom Mars iniş bölgesi sınıflandırması* konulu bitirme tezinin veri hazırlama ve ilk model denemelerini içerir.


---

## İçerik

```
DTM_deneme/
├── dtm_data.ipynb     # Tüm iş akışı: veri okuma → etiketleme → EDA → HQNN eğitimi → değerlendirme
├── requirements.txt   # Gerekli Python paketleri
└── README.md
```

> Ham DTM dosyaları (`.IMG`) boyutları nedeniyle repoda **yer almaz**; harici diskte tutulur (bkz. *Veri*).

---

## İş Akışı

### 1. DTM okuma ve eğim hesaplama
- `rasterio` ile DTM'nin **merkezinden 1000×1000 piksellik** bir pencere okunur.
- NoData ve fiziksel olarak anlamsız değerler (`< -10000`, `> 30000`) `NaN` yapılır.
- `np.gradient` ile yükseklikten **eğim (derece)** haritası türetilir.

### 2. Patch çıkarma ve kural tabanlı etiketleme
- 64×64 boyutlu pencereler, **stride 32** (%50 örtüşme) ile kaydırılarak çıkarılır; `NaN` içeren pencereler atlanır.
- Her patch için metrikler: `mean_slope_deg`, `max_slope_deg`, `roughness_m` (yükseklik standart sapması), `mean_elevation_m`.
- Etiket kuralı:

  ```
  Hazard (1)  ⇐  max_slope > 12°  VEYA  roughness > 0.4 m
  Safe   (0)  ⇐  aksi halde
  ```

- Model girdisi 2 kanallıdır: **[yükseklik, eğim]** → `(N, 64, 64, 2)`.

### 3. Keşifsel veri analizi (EDA)
- Yükseklik / eğim haritaları, örnek Safe & Hazard patch'leri
- Maksimum eğim histogramı (12° eşiği ile)
- 3B arazi yüzeyi ve patch merkezlerinin tabana izdüşümü
- Yükseklik–eğim / yükseklik–pürüzlülük Pearson korelasyonları
- Ham patch'ler üzerinde **PCA** ve **t-SNE** projeksiyonları

### 4. İki bölgenin birleştirilmesi ve dengeleme

| Bölge | DTM | Patch | Hazard | Safe |
|---|---|---|---|---|
| Jezero Crater | `DTEEC_016443_1980_015942_1980_U01` | 900 | 845 | 55 |
| Elysium Planitia | `DTEEC_034862_1835_035139_1835_U01` | 900 | 726 | 174 |
| **Toplam** | | **1800** | **1571** | **229** |

Azınlık sınıfına göre alt örnekleme yapılarak **458 patch'lik 50/50 dengeli küme** oluşturulur (229 Safe + 229 Hazard).

### 5. Normalizasyon
- **Yükseklik kanalı:** her patch kendi içinde min-max ile `[0, 1]` aralığına (göreceli topoğrafya).
- **Eğim kanalı:** `slope / 45°`, `[0, 1]` aralığına kırpılır.

### 6. Hibrit Kuantum Sinir Ağı (HQNN)

```
Girdi (2×64×64)
  └─ Conv2d(2→8, s=2) → ReLU → MaxPool(2)
  └─ Conv2d(8→16, s=2) → ReLU → AdaptiveAvgPool(1×1) → Flatten
  └─ Linear(16→4) → Tanh × π/2                     # 4 boyutlu açı vektörü
        │
        ▼
  4 kübitlik PennyLane devresi (default.qubit, parameter-shift)
    • RY açı gömme (angle embedding)
    • 2 katman: CNOT halkası + Rot(φ, θ, ω)
    • Ölçüm: ⟨Z⟩ her kübit için
        │
        ▼
  Linear(4→2) → logits (Safe / Hazard)
```

| Parametre | Sayı |
|---|---|
| Klasik | 1398 |
| Kuantum | 24 |
| **Toplam** | **1422** |

Eğitim: %80/%20 stratified split (366 / 92), batch 16, Adam (klasik lr = 0.003, kuantum lr = 0.01, weight decay = 1e-4), CrossEntropy, 10 epoch, CPU (~41 sn/epoch, toplam ~410 sn).

---

## Sonuçlar (test kümesi, n = 92)

| Metrik | Değer |
|---|---|
| Doğruluk | **%82.6** |
| ROC-AUC | **0.891** |
| Safe — precision / recall | 0.78 / 0.91 |
| Hazard — precision / recall | 0.89 / 0.74 |
| False Negative (tehlikeli bölgeye "güvenli" deme) | 12 |

### False Negative analizi
Yanlışlıkla güvenli sayılan 12 tehlikeli patch'in çoğu karar sınırına yakındır: ortalama maksimum eğim **10.99°** (eşik 12°), ortalama pürüzlülük **0.50 m** (eşik 0.40 m). Yani model en çok, tehlikeli sayılma sebebi yalnızca pürüzlülük olan ya da eğimi eşiğe yakın kalan patch'lerde hata yapıyor.

### Karar eşiği taraması (EDL risk analizi)
İnişte False Negative'in maliyeti False Positive'den çok daha yüksek olduğu için `P(Hazard)` eşiği tarandı:

| Eşik | FN (kaza riski) | FP (yanlış alarm) | Doğruluk |
|---|---|---|---|
| 0.25 | 0 | 37 | %59.8 |
| 0.28 | 1 | 33 | %63.0 |
| 0.30 | 2 | 28 | %67.4 |
| 0.35 | 4 | 18 | %76.1 |
| 0.40 | 8 | 14 | %76.1 |
| 0.45 | 10 | 11 | %77.2 |
| 0.50 | 12 | 4 | %82.6 |

---

## Kurulum

Python **3.14** ile geliştirildi.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
jupyter notebook dtm_data.ipynb
```

> `rasterio` için GDAL gerekir; macOS'ta wheel ile genelde sorunsuz kurulur, olmazsa `brew install gdal`.

## Veri

HiRISE DTM'leri (PDS formatında `.IMG`) [HiRISE DTM arşivinden](https://www.uahirise.org/dtm/) indirilebilir. Notebook şu klasör yapısını bekler:

```
<VERİ_KÖKÜ>/
├── Jezero Crater Data/raw/dtm_img/*.IMG
└── Elysium Planitia Data/raw/dtm_img/*.IMG
```

Notebook'taki yollar şu an harici diske sabitlenmiş durumda (`/Volumes/Umut_SSD/Bitirme Projesi/...`). Başka bir makinede çalıştırmak için 1. ve 9. hücrelerdeki `base_dir` / `elysium_dir` değişkenlerini kendi yolunuza göre güncelleyin.

---

## Bilinen Sınırlamalar ve Sonraki Adımlar

- **Etiketler kural tabanlı:** Etiketler, girdideki eğim/pürüzlülükten doğrudan bir eşik kuralıyla türetiliyor; model şu an bu kuralı yeniden öğreniyor. Bağımsız bir referans (ör. yayımlanmış iniş tehlike haritaları) ile doğrulama ileride eklenmeli.
- **Eşik test kümesinde seçildi:** Karar eşiği taraması aynı test kümesinde yapıldı; tarafsız tahmin için ayrı bir doğrulama kümesi kullanılmalı.
- **Küçük ve sınırlı veri:** Her bölgeden yalnızca 1 DTM ve DTM'nin yalnızca merkezi 1000×1000 alanı kullanıldı; dengeleme sonrası 458 örnek kaldı.
- **Örtüşen patch'ler:** Stride 32 nedeniyle komşu patch'ler %50 örtüşüyor; rastgele split'te eğitim ve test arasında mekânsal sızıntı olabilir. Mekânsal (blok) bölme önerilir.
- **Göreceli yükseklik normalizasyonu** her patch'in mutlak rölyef bilgisini siliyor; pürüzlülük bilgisi büyük ölçüde eğim kanalı üzerinden kalıyor.
- **Klasik karşılaştırma eksik:** Aynı CNN encoder'ın kuantum katmanı olmadan (ör. `Linear(4→4)` ile) eğitildiği bir baz model, kuantum katmanının katkısını ölçmek için gerekli.
- Kuantum devresi batch içinde örnek örnek çağrılıyor; `default.qubit` yerine `lightning.qubit` + `adjoint` türev ya da batch yayını ile eğitim hızlandırılabilir.

---

## Teknolojiler

`rasterio` · `NumPy` · `pandas` · `matplotlib` · `seaborn` · `scikit-learn` · `PyTorch` · `PennyLane`


