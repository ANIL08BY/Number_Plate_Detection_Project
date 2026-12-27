# 🚗 Number Plate Detection & ANPR Project

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://anil-number-plate-detection.streamlit.app/)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-ffcc00)](https://huggingface.co/Anl08By/Number_Plate_Detection_Project/tree/main)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Repository-181717?logo=github)](https://github.com/ANIL08BY/Number_Plate_Detection_Project)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Ultralytics YOLO](https://img.shields.io/badge/Ultralytics-YOLO11n-0052FF)](https://docs.ultralytics.com/)

Klasik bilgisayarlı görü teknikleri (**OpenCV Haar Cascade, Bilateral Filter, Canny & Kontur Analizi**) ile modern derin öğrenme tabanlı nesne tespiti (**Ultralytics YOLO11n**) ve optik karakter okumayı (**EasyOCR**) birleştiren uçtan uca **Otomatik Plaka Tanıma (ANPR)** sistemi.

---

## 🔗 Canlı Bağlantılar

- **🚀 Canlı Web Uygulaması (Streamlit):** [https://anil-number-plate-detection.streamlit.app/](https://anil-number-plate-detection.streamlit.app/)
- **🤗 Model Ağırlıkları (Hugging Face Hub):** [https://huggingface.co/Anl08By/Number_Plate_Detection_Project/tree/main](https://huggingface.co/Anl08By/Number_Plate_Detection_Project/tree/main)
- **💻 Kaynak Kodlar (GitHub):** [https://github.com/ANIL08BY/Number_Plate_Detection_Project](https://github.com/ANIL08BY/Number_Plate_Detection_Project)

---

## 📌 Proje Özeti ve Teknik Mimari

- **Pascal VOC -> YOLO Veri Dönüşümü:** Kaggle `andrewmvd/car-plate-detection` veri setindeki **433 araç görüntüsü** ve `.xml` sınır kutusu etiketleri `ElementTree` ile çözümlenmiş; veri sızıntısını önlemek için tekil görüntüler bazında **%80 eğitim / %20 doğrulama** olarak ayrılıp normalize YOLO formatına (`class_id x_center y_center width height`) dönüştürülmüştür.
- **İki Farklı Tespit Yaklaşımı:**
  1. **Derin Öğrenme (`YOLO11n`):** `640x640` çözünürlükte 25 epoch ince ayar (fine-tuning) yapılan hafif `yolo11n.pt` modeli ile eğik açı, gölge, parlama ve uzak mesafelerde yüksek `mAP` başarısı.
  2. **Klasik Görüntü İşleme (OpenCV Baseline):** `Haar Cascade` ve `Bilateral Filter + Canny Kenar + approxPolyDP` dörtgen en/boy oranı (`1.8 - 6.0`) filtrelemesi.
- **ROI İyileştirme ve EasyOCR Karakter Okuma:** Tespit edilen plaka bölgesi görüntüden kırpılır (`ROI Crop`), küçük karakterlerin netliğini artırmak amacıyla gri tonlama ve **`2x` bikübik büyütme (`cv2.INTER_CUBIC`)** uygulanır ve `EasyOCR` ile plaka metni okunur.

---

## 🗂️ Proje Dizin Yapısı

```text
Number_Plate_Detection_Project/
├── Number_Plate_Detection_Project_Solution.ipynb  # XML ayrıştırma, OpenCV, YOLO11n eğitimi ve EasyOCR
├── app.py                                         # Hugging Face entegrasyonlu Streamlit ANPR arayüzü
├── requirements.txt                               # Python kütüphane bağımlılıkları (CPU optimize)
├── packages.txt                                   # Linux / Streamlit Cloud sistem kütüphaneleri (libgl1)
├── .gitignore                                     # Git takip dışı dosya kuralları
└── README.md                                      # Proje dokümantasyonu
```

> **Not:** Eğitilen `best_number_plate_yolo.pt` ağırlık dosyası ve `plate_anpr_config.joblib` yapılandırması [Hugging Face Hub](https://huggingface.co/Anl08By/Number_Plate_Detection_Project/tree/main) üzerinden otomatik çekilmektedir.

---

## ⚙️ Kurulum ve Yerel Çalıştırma

1. **Depoyu klonlayın:**
   ```bash
   git clone https://github.com/ANIL08BY/Number_Plate_Detection_Project.git
   cd Number_Plate_Detection_Project
   ```

2. **Bağımlılıkları kurun:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Streamlit uygulamasını çalıştırın:**
   ```bash
   streamlit run app.py
   ```

---

## 🖥️ Kullanım Alanları

- **Otopark ve Kampüs Giriş Otomasyonu:** Araç görüntüsünden plaka kutusunun bulunması, kırpılması ve metin olarak veritabanı sorgusuna hazır hale getirilmesi.
- **Yöntem Karşılaştırması:** Yan menüden `YOLO11n + EasyOCR` ile `Klasik OpenCV` yöntemleri arasında geçiş yaparak zorlu ışık/açı koşullarındaki farkın incelenmesi.