# BMM4111 Makine Öğrenmesi — Dönem Ödevi
**Bir Veri Kümesi, Üç Problem: Sınıflandırma, Regresyon ve Kümeleme**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/basdemirmelih/bmm4111-ml-fifa22/blob/main/BMM4111_FIFA22_ML_Odevi.ipynb)

Bu depo, Balıkesir Üniversitesi Bilgisayar Mühendisliği Bölümü **BMM4111 Makine Öğrenmesi** dersi dönem ödevi kapsamında hazırlanan uçtan uca makine öğrenmesi çalışmasını içerir.

---

## 1. Veri Kümesi ve Kaynak
* **Veri Kümesi:** FIFA 22 Complete Player Dataset (`players_22.csv` — 12,97 MB, depo içinde doğrudan barındırılır)
* **Özgün Kaynak:** [Kaggle — FIFA 22 Complete Player Dataset (Stefano Leone)](https://www.kaggle.com/datasets/stefanoleone992/fifa-22-complete-player-dataset)
* **Boyut:** **19.239 gözlem (futbolcu)** × **110 ham sütun**
* **Temiz Özellik Havuzu ($X$):**
  * Sınıflandırma ve regresyonda: **23 sayısal + 3 kategorik = 26 özellik** (tüm gözlemlerde 0 eksik değer).
  * Kümelemede: Öklid uzaklığının geometrik tutarlılığı nedeniyle yalnızca **23 sayısal özellik**.

---

## 2. Çalışma Kapsamı ve Temel Bulgular
Aynı veri kümesi üzerinde, **hedef izolasyonu** ve **iki aşamalı doğrulama (önce yalnız eğitimde CV ile model seçimi, ardından nihai test değerlendirmesi)** protokolüyle üç farklı öğrenme görevi çözülmüştür:

1. **Sınıflandırma — Ana Mevki Tahmini (`position_group`, 26 özellik):**
   * **Hedef:** `player_positions` ilk etiketinden türetilen 4 sınıf — `Orta Saha` (7.033 / %36,6), `Defans` (6.394 / %33,2), `Forvet` (3.680 / %19,1), `Kaleci` (2.132 / %11,1).
   * **Yöntem:** `%80/%20 Stratified Split` (15.391 eğitim / 3.848 test); Aşama 1'de tüm modeller için yalnız eğitim kümesinde 5-katlı Stratified CV (`Macro-F1`) ve model seçimi, Aşama 2'de nihai test değerlendirmesi.
   * **Sonuç Özeti:**
     * `DummyClassifier` (Baseline): CV `0,1338` | Test `0,1339` (Acc: `%36,56`)
     * `RandomForestClassifier`: CV `0,9010` | Eğt/Test `0,9759 / 0,9088`
     * `ANN — Deney A (256-128-64, alpha=1e-5, EarlyStop=False)`: CV `0,8866` | Eğt/Test `1,0000 / 0,8895` *(belirgin aşırı uyum)*
     * **`ANN — Deney B (64-32, alpha=0.5, EarlyStop=True)`:** CV **`0,9036`** | Eğt/Test **`0,9094 / 0,9091`** *(Test Acc: `%89,99`; mimari sadeleştirme + L2 + erken durdurmanın birleşik etkisiyle ihmal edilebilir düzeyde aşırı uyum)*
   * **Kaleci Sınıfı Notu:** Kaleci sınıfındaki %100 başarım, `goalkeeping_*` aralıklarının saha oyuncularıyla hiç kesişmemesi (`41–92` vs. `2–37`) ve FIFA oyun motorunun tüm kalecilere `skill_moves = 1` ataması (%100 vs. %0) nedeniyle yüksek doğal ayrılabilirlikten kaynaklanmaktadır; modelin asıl ayırt edici performansı saha oyuncuları (`Defans / Orta Saha / Forvet`) arasındadır.

2. **Regresyon — Genel Güç Puanı Tahmini (`overall`, 26 özellik):**
   * **Hedef:** `47–93` aralığında 47 farklı sıralı değer alan `overall` puanı (Ort: `65,77`, Std: `6,88`; geniş aralıklı aralık-ölçekli nicel puan olarak regresyonda **yaklaşık sürekli** hedef olarak modellenmiştir).
   * **Yöntem:** `%80/%20 Split`, Aşama 1'de yalnız eğitim kümesinde 5-katlı CV (`RMSE`) ile model seçimi, Aşama 2'de eğitim ve test için `MAE`, `MSE`, `RMSE`, `R²`, `MAPE` değerlendirmesi.
   * **Sonuç Özeti (Eğitim / Test):**
     * `DummyRegressor` (Baseline): CV RMSE `6,889` | RMSE `6,890 / 6,841` | R² `0,0000 / -0,0000`
     * `Ridge (alpha=10.0)`: CV RMSE `2,474` | RMSE `2,467 / 2,471` | R² `0,8718 / 0,8696` | MAPE `%2,99 / %3,03`
     * **`RandomForestRegressor`:** CV RMSE **`1,343`** | MAE `0,445 / 0,984` | RMSE **`0,615 / 1,277`** | R² **`0,9920 / 0,9652`** | MAPE **`%0,69 / %1,52`**

3. **Kümeleme — Gözetimsiz Oyuncu Profili Keşfi (23 sayısal özellik):**
   * **Yöntem:** Tüm hedefler dışarıda bırakılarak yalnızca **23 sayısal özellik** üzerinde `SimpleImputer` + `StandardScaler` + `KMeans` (`n_init = 20`, $k = 2..10$; Silhouette skoru `sample_size = 5000`, `random_state = 42` ile hesaplanmıştır).
   * **Sonuç Özeti:** Dirsek kırılması ($k=2\to 3$: -%18,06, $k=3\to 4$: -%14,30, $k=4\to 5$: -%8,35) ve Silhouette dengesi (`0,2207`) doğrultusunda **$k = 4$** seçilmiştir. Kaleciler ayrı bir ada olarak ayrışırken; güçlü savunmacılar, genç/hızlı hücum-kanat oyuncuları ve deneyimli teknik/komple saha oyuncuları sınır bölgelerde futbolun geçiş rollerine uygun biçimde kısmen örtüşen 3 saha profili oluşturmuştur (PCA 2B toplam açıklanan varyans: **%64,1**).

---

## 3. Veri Sızıntısı ve Tekrarlanabilirlik Önlemleri
* Tüm ön işleme adımları (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) `ColumnTransformer` ve `Pipeline` içerisine alınarak **yalnızca eğitim verisinden (ve CV katmanlarının kendi eğitim parçasından) `fit` edilmesi** sağlanmıştır.
* Hedef değişkenler ve bilinen sızıntı kaynakları (`overall`, `potential`, `value_eur`, `wage_eur`, `release_clause_eur`, `international_reputation`, `player_positions`, `club_position`, `ls..gk`, `pace..physic`, `goalkeeping_speed`) özellik matrisi $X$'ten sistematik olarak dışlanmış ve kod içinde `assert` ile doğrulanmıştır.
* Tüm rastgele işlemler `RANDOM_STATE = 42` ile sabitlenmiştir.

---

## 4. Nasıl Çalıştırılır?

### Seçenek A — Google Colab (Tek Tıkla — Önerilen)
1. Yukarıdaki **Open in Colab** rozetine veya doğrudan şu bağlantıya tıklayın:  
   `https://colab.research.google.com/github/basdemirmelih/bmm4111-ml-fifa22/blob/main/BMM4111_FIFA22_ML_Odevi.ipynb`
2. Üst menüden **Çalışma Zamanı → Tümünü Çalıştır (Runtime → Run all)** seçeneğine tıklayın.
3. Defter, `players_22.csv` dosyasını otomatik olarak bu GitHub deposunun raw bağlantısından (`https://raw.githubusercontent.com/basdemirmelih/bmm4111-ml-fifa22/main/players_22.csv`) indirir ve tüm sonuçlar ile grafikleri yeniden üretir.

### Seçenek B — Yerel Ortam (Python 3.10+)
```bash
git clone https://github.com/basdemirmelih/bmm4111-ml-fifa22.git
cd bmm4111-ml-fifa22
pip install numpy pandas matplotlib seaborn scikit-learn jupyter nbconvert
jupyter notebook BMM4111_FIFA22_ML_Odevi.ipynb
```

---

## 5. Depo İçeriği
* `BMM4111_FIFA22_ML_Odevi.ipynb` — Tüm analiz, modelleme, görselleştirme ve kayıtlı çıktıları içeren Jupyter/Colab defteri.
* `players_22.csv` — FIFA 22 ham veri kümesi (19.239 × 110, 12,97 MB).
* `README.md` — Veri kaynağı, deney tasarımı, temel sonuçlar ve çalıştırma yönergeleri.
* `.gitignore` — Geçici ve yerel çalışma dosyalarını dışlayan Git yapılandırması.
