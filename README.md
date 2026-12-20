## Proje Amacı

Bu projede, bir görevin özellikleri ve kullanıcıya ait durum bilgilerini kullanarak görevin kaç dakika erteleneceğini tahmin etmeye çalıştım. Tahmin edilen değişken `Procrastination_Mins` olduğu için problem bir regresyon problemidir. Modelleri MAE, RMSE ve R² metrikleriyle değerlendirdim. Kullanılan veri seti, 850 sanal katılımcının zaman içindeki görev kayıtlarını içeren sentetik bir veri setidir.

## Denenen Yöntemler ve Sonuçlar

### 1. Başlangıç Modelleri ve Algoritma Karşılaştırması

- Ortalama ve medyan tahminleri baseline olarak kullanıldı.
- Doğrusal regresyon, karar ağacı, Random Forest ve Histogram Gradient Boosting modelleri karşılaştırıldı.
- Katılımcıların eğitim ve doğrulama kümelerine karışmasını önlemek için 5 katlı `GroupKFold` kullanıldı.
- En iyi sonuç, Histogram Gradient Boosting modelinin mutlak hata kullanan sürümünde elde edildi: **MAE 27,78 dakika**. Medyan baseline’a göre iyileşme yaklaşık **%7,75** oldu; ancak tahmin başarısı sınırlı kaldı.

### 2. Özellik Üretimi ve Senaryo Karşılaştırması

- Kullanıcıların geçmiş görevlerinden dört özellik üretildi. Bu özelliklerin eklenmesi MAE’yi yalnızca **0,02 dakika** düşürdü.
- Farklı girdi senaryoları optimize edilmiş modelle karşılaştırıldı.
- `Focus_Level` çıkarıldığında MAE **0,76 dakika** arttı; en belirgin katkıyı bu değişken sağladı.
- `Profile` veya tüm kategorik değişkenler çıkarıldığında MAE yaklaşık **0,02 dakika** arttı. En iyi sonuç tüm girdilerle elde edildi.

### 3. Hiperparametre Optimizasyonu

- Histogram Gradient Boosting modeli 12 parametre kombinasyonu ve 5 katlı çapraz doğrulamayla optimize edildi.
- En iyi MAE **27,7743 dakika** oldu. Önceki **27,7798 dakika** sonucuna kıyasla iyileşme çok küçük kaldı.

### 4. Mevcut Kullanıcı Senaryosu

- Her kullanıcının eski tarihli görevleri eğitimde, sonraki görevleri testte kullanıldı.
- Ortak model **28,32 dakika**, kullanıcıya özel model **29,35 dakika MAE** verdi.
- Kullanıcıya özel model, kullanıcıların yaklaşık **%8’inde** ortak modelden daha başarılı oldu. Bu deneyde her kullanıcı için ayrı model eğitmek ortak modele üstünlük sağlamadı.

## Dosya Yapısı ve Çalıştırma

Ana veri seti `data/original_dataset.csv` konumundadır. Kodlar Spyder’da proje klasöründen çalıştırılmalıdır.

### Temel modelleme akışı

- `preprocess.py`: Veriyi seçilen girdilerle hazırlar; katılımcı bazlı eğitim ve test kümelerini oluşturur.
- `baseline.py`: Ortalama ve medyan tahminleriyle referans sonuçları hesaplar.
- `train.py`, `train_tree.py`, `train_forest.py`, `train_boosting.py`: Farklı regresyon modellerini karşılaştırır.
- `feature_engineering.py` ve `train_history.py`: Geçmiş görevlerden özellik üretip katkılarını inceler.
- `ablation.py` ve `scenario_compare.py`: Tek tek değişkenleri ve farklı girdi gruplarını karşılaştırır.
- `tune.py`: Histogram Gradient Boosting modelinin hiperparametrelerini arar.

### Mevcut kullanıcı deneyi

- `temporal_preprocess.py`: Her kullanıcı için eski tarihli görevleri eğitim, sonraki görevleri test verisi olarak ayırır.
- `personalized_compare.py`: Ortak model, kullanıcıya özel model ve geçmiş medyanını karşılaştırır.

Sonuç dosyaları `results/` klasörüne kaydedilir. Ana modelleme akışında nihai test kümesi model seçimi sırasında kullanılmaz.