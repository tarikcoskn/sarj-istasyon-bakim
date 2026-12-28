# Şarj istasyonu arıza ve bakım paneli

Elektrikli Taşıtlar dersi için sentetik veriyle çalışan eğitim simülasyonu. Gerçek cihaz koruması veya saha bakım kararı için doğrulanmamıştır.

## Çalıştırma

Windows paketinde SarjPaneli.exe dosyasını açın. Yanındaki klasörleri koruyun. İlk açılışta modeller hazırlanır ve yerel tarayıcı açılır. Konsol penceresini kapatınca panel durur.

Kaynak kodla çalıştırmak için proje dizininde aşağıdaki komutları kullanın.

~~~shell
python -m pip install -r requirements.txt
python generate_synthetic_data.py
python src/models/train_model.py
python -m streamlit run app/dashboard.py
~~~

Panel, Python sürümleri arasındaki model uyumsuzluğunu önlemek için eğitim fonksiyonunu ilk açılışta çağırır ve sonucu önbelleğe alır. models klasörü yerel eğitimin çıktısıdır. reports/metrics.json aynı çalışmanın sonuçlarını içerir. Kütüphane sürümleri skorları biraz değiştirebilir.

## Deney

30 ünite, 90 gün. Sabit başlangıç serisi data/raw/baseline.csv içindedir. Üretici, özgün olay etiketlerini koruyarak bazı arızalardan önce kademeli belirtiler ve arızasız günlerde geçici sapmalar ekler. Beklenen güç, talep ile anma gücünün küçüğüdür. Gerçekleşen güç sentetiktir. Güç düşüşü sınıfı için doğrudan büyük sapma üretildiğinden bu sınıfın test başarısı sahaya genellenemez.

İlk 72 gün eğitim, son 18 gün test. Güncel durum için dört sınıflı Random Forest, normal eğitim kayıtları için Isolation Forest kullanılır. İkinci Random Forest normal bir günün ardından üç gün içinde arıza başlayıp başlamayacağını tahmin eder. Son ölçüm ve iki gün önceye göre fark kullanılır. Gelecek yalnızca hedef oluşturmada ve sentetik senaryo üretiminde kullanılır. Eğitim hedefi teste taşan günler çıkarılır. Son üç günün sonucu bilinmediği için test puanına girmez. Skorlar kalibre edilmiş olasılık değildir. Erken uyarı değerlendirme birimi istasyon-gündür.

Simülasyon sekmesinde önce Normal, ardından Erken uyarı ve Güç düşüşü örneklerini seçin. Hazır örnekler elle düzenlenebilir. 75 °C ve skor eşikleri bu eğitim senaryosuna özgüdür.

## Windows paketi

PyInstaller kurulu ortamda python -m PyInstaller SarjPaneli.spec komutunu çalıştırın. dist/SarjPaneli klasörüne app/dashboard.py, src/models/train_model.py ve data/raw/ev_charging_stations_data.csv dosyalarını alt klasörleriyle kopyalayın.
