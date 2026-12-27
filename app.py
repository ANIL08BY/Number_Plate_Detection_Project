import os

# Streamlit Cloud üzerinde Ultralytics yazma izni uyarılarını önlemek için geçici dizin ayarla
os.environ["YOLO_CONFIG_DIR"] = "/tmp/Ultralytics"

import re
import urllib.request
import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from huggingface_hub import hf_hub_download, list_repo_files
from ultralytics import YOLO
import easyocr

# Sayfa yapılandırması
st.set_page_config(
    page_title="Araç Plaka Tespiti ve Okuma (ANPR)",
    page_icon="🚗",
    layout="wide"
)

# Hugging Face Model Hub depo kimliği
HF_REPO_ID = "Anl08By/Number_Plate_Detection_Project"
LOCAL_MODEL_DIR = "saved_models_number_plate"
HAAR_PLATE_XML_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/4.x/"
    "data/haarcascades/haarcascade_russian_plate_number.xml"
)


def resolve_artifact_path(filename):
    """Önce yerel klasöre, ardından Hugging Face alt klasörüne, son olarak kök dizin ve tüm depo ağacına bakar."""
    local_candidate = os.path.join(LOCAL_MODEL_DIR, filename)
    if os.path.exists(local_candidate):
        return local_candidate

    # 1. Klasör olarak sürükle-bırak yüklemelerinde oluşan alt klasör yolu
    try:
        return hf_hub_download(repo_id=HF_REPO_ID, filename=f"{LOCAL_MODEL_DIR}/{filename}")
    except Exception:
        pass

    # 2. Doğrudan kök dizin yolu
    try:
        return hf_hub_download(repo_id=HF_REPO_ID, filename=filename)
    except Exception:
        pass

    # 3. Farklı isimli veya iç içe alt klasör varsa depo dosya listesini tarayarak bul
    repo_files = list_repo_files(repo_id=HF_REPO_ID)
    for rfile in repo_files:
        if rfile == filename or rfile.endswith(f"/{filename}"):
            return hf_hub_download(repo_id=HF_REPO_ID, filename=rfile)

    return hf_hub_download(repo_id=HF_REPO_ID, filename=f"{LOCAL_MODEL_DIR}/{filename}")


def load_optional_plate_cascade():
    """OpenCV sürümünde CascadeClassifier mevcutsa yükler; OpenCV 5.x ortamında None döndürerek Canny kontur moduna geçer."""
    if not hasattr(cv2, "CascadeClassifier"):
        return None

    xml_path = ""
    if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
        candidate = os.path.join(cv2.data.haarcascades, "haarcascade_russian_plate_number.xml")
        if os.path.exists(candidate):
            xml_path = candidate

    if not xml_path:
        xml_path = "/tmp/haarcascade_russian_plate_number.xml"
        if not os.path.exists(xml_path):
            try:
                urllib.request.urlretrieve(HAAR_PLATE_XML_URL, xml_path)
            except Exception:
                return None

    if xml_path and os.path.exists(xml_path):
        cascade = cv2.CascadeClassifier(xml_path)
        if not cascade.empty():
            return cascade
    return None


@st.cache_resource(show_spinner="YOLO11n plaka modeli ve EasyOCR motoru yükleniyor...")
def load_anpr_resources():
    """Eğitilmiş YOLO11n modelini, ANPR yapılandırmasını ve EasyOCR okuyucusunu önbelleğe yükler."""
    default_cfg = {
        "class_names": {0: "license_plate"},
        "imgsz": 640,
        "conf_thresh": 0.35,
        "ocr_languages": ["en"],
        "ocr_upscale_factor": 2.0
    }

    try:
        cfg_path = resolve_artifact_path("plate_anpr_config.joblib")
        config = joblib.load(cfg_path)
    except Exception:
        config = default_cfg

    weights_path = resolve_artifact_path("best_number_plate_yolo.pt")
    yolo_detector = YOLO(weights_path)

    ocr_langs = config.get("ocr_languages", ["en"])
    os.makedirs("/tmp/EasyOCR", exist_ok=True)
    reader = easyocr.Reader(ocr_langs, gpu=False, model_storage_directory="/tmp/EasyOCR")

    plate_cascade = load_optional_plate_cascade()
    return yolo_detector, reader, config, plate_cascade


def clean_plate_string(raw_texts):
    """OCR çıktısındaki gürültülü sembolleri temizleyerek okunabilir plaka metni üretir."""
    joined = " ".join(raw_texts).upper().strip()
    cleaned = re.sub(r"[^A-Z0-9\- ]", "", joined).strip()
    return cleaned if cleaned else "OKUNAMADI"


def detect_classic_opencv_boxes(image_bgr, plate_cascade):
    """Klasik Haar Cascade (mevcutsa) ve Canny dörtgen kontur analiziyle plaka kutusu adaylarını döndürür."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    boxes = []

    if plate_cascade is not None:
        detected = plate_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 15))
        for (x, y, w, h) in detected:
            boxes.append((int(x), int(y), int(x + w), int(y + h), 0.50))

    if len(boxes) == 0:
        filtered = cv2.bilateralFilter(gray, 11, 17, 17)
        edged = cv2.Canny(filtered, 30, 200)
        contours, _ = cv2.findContours(edged, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:15]

        for cnt in contours:
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) == 4:
                x, y, w, h = cv2.boundingRect(approx)
                aspect_ratio = w / float(max(h, 1))
                if 1.8 <= aspect_ratio <= 6.0 and w > 45:
                    boxes.append((int(x), int(y), int(x + w), int(y + h), 0.45))
                    break
    return boxes


def run_anpr_pipeline(image_rgb, detector, ocr_reader, plate_cascade, method, conf_thresh, upscale_factor):
    """Seçilen tespit yöntemiyle plakaları bulur, kırpar, iyileştirir ve EasyOCR ile metne çevirir."""
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    annotated_rgb = image_rgb.copy()
    raw_boxes = []

    if method == "YOLO11n Derin Öğrenme + EasyOCR (Önerilen)":
        yolo_res = detector(image_bgr, conf=conf_thresh, verbose=False)[0]
        for box, score in zip(yolo_res.boxes.xyxy.int().tolist(), yolo_res.boxes.conf.tolist()):
            raw_boxes.append((box[0], box[1], box[2], box[3], float(score)))
    else:
        raw_boxes = detect_classic_opencv_boxes(image_bgr, plate_cascade)

    plate_records = []
    img_h, img_w = image_rgb.shape[:2]

    for idx, (x1, y1, x2, y2, score) in enumerate(raw_boxes, start=1):
        x1_c, y1_c = max(0, x1), max(0, y1)
        x2_c, y2_c = min(img_w, x2), min(img_h, y2)
        crop_rgb = image_rgb[y1_c:y2_c, x1_c:x2_c]
        if crop_rgb.size == 0:
            continue

        crop_gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
        crop_upscaled = cv2.resize(
            crop_gray,
            None,
            fx=upscale_factor,
            fy=upscale_factor,
            interpolation=cv2.INTER_CUBIC
        )
        ocr_raw = ocr_reader.readtext(crop_upscaled, detail=0)
        plate_text = clean_plate_string(ocr_raw)

        cv2.rectangle(annotated_rgb, (x1_c, y1_c), (x2_c, y2_c), (0, 210, 70), 3)
        tag = f"#{idx} {plate_text} ({score * 100:.1f}%)"
        cv2.putText(
            annotated_rgb,
            tag,
            (x1_c, max(25, y1_c - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 210, 70),
            2
        )

        plate_records.append({
            "Plaka No": f"Plaka #{idx}",
            "Okunan Plaka Metni": plate_text,
            "Tespit Güveni (%)": round(score * 100, 2),
            "Konum (x1, y1, x2, y2)": f"({x1_c}, {y1_c}, {x2_c}, {y2_c})",
            "crop_rgb": crop_rgb,
            "crop_enhanced": crop_upscaled
        })

    return annotated_rgb, plate_records


yolo_model, easyocr_reader, anpr_cfg, haar_plate_cascade = load_anpr_resources()

# Yan menü kontrolleri
with st.sidebar:
    st.header("⚙️ ANPR ve OCR Ayarları")
    detection_mode = st.selectbox(
        "Tespit Yöntemi",
        [
            "YOLO11n Derin Öğrenme + EasyOCR (Önerilen)",
            "Klasik OpenCV (Canny Kontur / Haar) + EasyOCR"
        ]
    )
    default_conf = float(anpr_cfg.get("conf_thresh", 0.35))
    conf_slider = st.slider(
        "YOLO Güven Eşiği (Confidence)",
        min_value=0.15,
        max_value=0.85,
        value=default_conf,
        step=0.05
    )
    default_upscale = float(anpr_cfg.get("ocr_upscale_factor", 2.0))
    upscale_slider = st.slider(
        "OCR Bikübik Büyütme Çarpanı",
        min_value=1.0,
        max_value=3.5,
        value=default_upscale,
        step=0.5,
        help="Küçük plakaları karakter okuma öncesinde büyüterek EasyOCR başarısını artırır."
    )

    if "val_map50" in anpr_cfg:
        st.markdown("---")
        st.caption(
            f"**Model Doğrulama Performansı:** mAP@50: `%{anpr_cfg['val_map50'] * 100:.1f}` | "
            f"mAP@50-95: `%{anpr_cfg.get('val_map50_95', 0.0) * 100:.1f}`"
        )
    st.markdown("---")
    st.markdown(f"**Model Deposu:** [Hugging Face Hub](https://huggingface.co/{HF_REPO_ID})")

# Ana başlık
st.title("🚗 Araç Plaka Tespiti ve Otomatik Plaka Okuma (ANPR)")
st.markdown(
    "Bu uygulama, özel eğitilmiş **Ultralytics YOLO11n** nesne tespit modeliyle araç üzerindeki plaka "
    "bölgesini lokalize eder, kırpılan kesiti iyileştirir ve **EasyOCR** ile plaka karakterlerini metne dönüştürür."
)

tab_upload, tab_camera = st.tabs(["🖼️ Araç Görseli Yükle", "📷 Kamera ile Çek"])
input_pil = None

with tab_upload:
    uploaded_car = st.file_uploader(
        "Araç fotoğrafı yükleyin (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"]
    )
    if uploaded_car is not None:
        input_pil = Image.open(uploaded_car).convert("RGB")

with tab_camera:
    cam_car = st.camera_input("Kamerayla araç/plaka fotoğrafı çekin")
    if cam_car is not None:
        input_pil = Image.open(cam_car).convert("RGB")

if input_pil is not None:
    car_rgb = np.array(input_pil)
    annotated_car, detected_plates = run_anpr_pipeline(
        car_rgb,
        yolo_model,
        easyocr_reader,
        haar_plate_cascade,
        detection_mode,
        conf_slider,
        upscale_slider
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Orijinal Araç Görüntüsü")
        st.image(car_rgb, use_container_width=True)
    with c2:
        st.subheader("Plaka Lokalizasyonu ve OCR Çıktısı")
        st.image(annotated_car, use_container_width=True)

    if len(detected_plates) == 0:
        st.warning("Görüntüde eşik değerinin üzerinde bir plaka tespit edilemedi. Yan menüden güven eşiğini düşürmeyi deneyebilirsiniz.")
    else:
        st.subheader(f"🔍 Tespit Edilen Plakalar ({len(detected_plates)} Adet)")
        for item in detected_plates:
            p_col1, p_col2, p_col3 = st.columns([1.2, 1.2, 2.0])
            with p_col1:
                st.image(item["crop_rgb"], caption=f"{item['Plaka No']} (Kırpılan ROI)", use_container_width=True)
            with p_col2:
                st.image(item["crop_enhanced"], caption="OCR Ön İşleme (Gri + 2x Büyütme)", use_container_width=True)
            with p_col3:
                st.success(f"**Okunan Plaka:** `{item['Okunan Plaka Metni']}`")
                st.write(f"**Tespit Güven Skoru:** `%{item['Tespit Güveni (%)']:.2f}`")
                st.write(f"**Kutu Koordinatları:** `{item['Konum (x1, y1, x2, y2)']}`")

        summary_df = pd.DataFrame([
            {
                "Plaka": p["Plaka No"],
                "Okunan Metin": p["Okunan Plaka Metni"],
                "YOLO Güven Skoru (%)": p["Tespit Güveni (%)"],
                "Sınır Kutusu": p["Konum (x1, y1, x2, y2)"]
            }
            for p in detected_plates
        ])
        st.dataframe(summary_df, use_container_width=True, hide_index=True)
else:
    st.info("Plaka tespiti ve karakter okuma işlemini başlatmak için bir araç fotoğrafı yükleyin.")
