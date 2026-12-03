# Yapay Zeka Destekli Akıllı Hız Radarı 

Python, OpenCV ve Ultralytics YOLOv8 (`yolov8n.pt`) kullanarak gerçek zamanlı araç/nesne tespiti yapan, çift çizgi geçiş zamanlaması ve anlık hareket takibi ile `km/s` cinsinden hız hesaplayan ve limit aşımlarını kanıt fotoğrafı (`.jpg`) ile kayıt tablosuna (`.csv`) aktaran hız radarı uygulamasıdır.

## Öne Çıkan Özellikler

* **Gerçek Zamanlı Tespit ve Takip:** `yolov8n.pt` modeli ile nesne ve araç algılama (`NO:1`, `NO:2`...), merkez mesafesi eşleştirme ve kutu koordinat yumuşatma (`KUTU_YUMUSATMA`).
* **Uzak Nesne Hassasiyeti:** Uzaktaki küçük araçları kaçırmamak için ayarlanabilir güven eşiği (`GUVEN_ESIGI`) ve yüksek giriş çözünürlüğü (`MODEL_IMG_SIZE = 960`).
* **Hız Hesaplama ve Görsel Uyarı:** İki yatay ölçüm çizgisi (`CIZGI_1_Y`, `CIZGI_2_Y`) arasında çift yönlü geçiş süresi ölçümü ve çerçeve üzerinde anlık hız etiketi (`NO:X | ... km/s`). Limit aşımında çerçeve ve etiket kırmızıya döner.
* **Otomatik İhlal Kaydı:** Hız sınırı (`HIZ_LIMITI_KMH`) aşıldığında ekran görüntüsü `ihlal_fotolari/` klasörüne kaydedilir ve kayıt detayı `radar_kayitlari.csv` dosyasına eklenir.
* **Esnek Kamera Desteği:** Dahili/harici USB kamera veya USB kablo üzerinden sanal kamera uygulamaları (DroidCam, Iriun, Camo) ile çalışabilme desteği.

## Proje Yapısı

```text
yz_destekli_hiz_radari/
├── radar.py                  # Ana hız radarı ve ihlal kayıt uygulaması
├── kamera_test.py            # Bağlı kameraların indeks (0, 1, 2...) ve çözünürlük testi
├── akilli_hiz_radari_a3_afis.pdf # Kurumsal A3 tanıtım afişi
├── .gitignore                # Sanal ortam, model ağırlıkları ve kayıt dosyası kuralları
└── README.md                 # Proje dokümantasyonu