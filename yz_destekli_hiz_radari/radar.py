import csv
import os
import time
from datetime import datetime
import cv2
import numpy as np
from ultralytics import YOLO

# --- AYARLAR ---
KAMERA_INDEX = 1               # Harici USB kamera icin 1 (veya RTSP/HTTP URL)
GERCEK_MESAFE_METRE = 5.0        # CIZGI_1_Y ile CIZGI_2_Y arasi gercek mesafe (metre)
HIZ_LIMITI_KMH = 50.0            # Limit asimi siniri (km/s)
CSV_DOSYASI = "radar_kayitlari.csv"
IHLAL_KLASORU = "ihlal_fotolari"

# Yatay olcum cizgileri (piksel)
CIZGI_1_Y = 200
CIZGI_2_Y = 380

# Uzaktaki araclar icin model ve esik ayarlari
SADECE_ARAC_SINIFLARI = True     # Masa testi icin False yapabilirsin
ARAC_SINIF_IDLERI = {1, 2, 3, 5, 7}  # bisiklet, araba, motosiklet, otobus, kamyon
GUVEN_ESIGI = 0.25               # Uzaktaki kucuk araclari yakalamak icin dusuruldu
MODEL_IMG_SIZE = 960             # 640 yerine 960 veya 1280 uzaktaki araclari netlestirir

KUTU_YUMUSATMA = 0.55
ESLESME_MESAFESI = 120.0
KAYIP_SURESI_SN = 1.5


def dosya_ve_klasor_hazirla(csv_adi, klasor_adi):
    os.makedirs(klasor_adi, exist_ok=True)
    if not os.path.exists(csv_adi):
        with open(csv_adi, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Tarih_Saat", "No", "Gecen_Sn", "Hiz_Kmh", "Limit_Kmh", "Fotograf", "Durum"])


def ihlal_kaydet(csv_adi, klasor_adi, frame, no, gecen_sn, hiz_kmh, limit_kmh):
    simdi = datetime.now()
    now_str = simdi.strftime("%Y-%m-%d %H:%M:%S")
    dosya_damgasi = simdi.strftime("%Y%m%d_%H%M%S_%f")[:-3]
    foto_yolu = os.path.join(klasor_adi, f"ihlal_NO{no}_{dosya_damgasi}.jpg")
    cv2.imwrite(foto_yolu, frame)

    with open(csv_adi, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([now_str, f"NO:{no}", f"{gecen_sn:.3f}", f"{hiz_kmh:.1f}", f"{limit_kmh:.1f}", foto_yolu, "LIMIT_ASIMI"])

    return foto_yolu


def kamera_ac(kaynak):
    if isinstance(kaynak, int):
        cap = cv2.VideoCapture(kaynak, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(kaynak)
        if not cap.isOpened() and kaynak != 0:
            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        return cap
    return cv2.VideoCapture(kaynak)


def cizgi_kesildi_mi(y_onceki, y_simdi, cizgi_y):
    return (y_onceki <= cizgi_y <= y_simdi) or (y_simdi <= cizgi_y <= y_onceki)


def kutu_yumusat(eski_kutu, yeni_kutu, alfa):
    if eski_kutu is None:
        return yeni_kutu
    ex, ey, ew, eh = eski_kutu
    nx, ny, nw, nh = yeni_kutu
    return (
        int(round(alfa * ex + (1.0 - alfa) * nx)),
        int(round(alfa * ey + (1.0 - alfa) * ny)),
        int(round(alfa * ew + (1.0 - alfa) * nw)),
        int(round(alfa * eh + (1.0 - alfa) * nh)),
    )


def main():
    dosya_ve_klasor_hazirla(CSV_DOSYASI, IHLAL_KLASORU)
    model = YOLO("yolov8n.pt")
    cap = kamera_ac(KAMERA_INDEX)

    if not cap.isOpened():
        print("Kamera acilamadi. KAMERA_INDEX degerini kontrol et.")
        return

    takip = {}
    sonraki_no = 1
    piksel_mesafe = max(1, abs(CIZGI_2_Y - CIZGI_1_Y))
    metre_per_piksel = GERCEK_MESAFE_METRE / piksel_mesafe

    print("Radar basladi. Cikmak icin pencere aktifken 'q' tusuna bas.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Kameradan kare alinamadi.")
            break

        if isinstance(KAMERA_INDEX, int):
            frame = cv2.flip(frame, 1)

        cv2.line(frame, (0, CIZGI_1_Y), (frame.shape[1], CIZGI_1_Y), (255, 255, 0), 2)
        cv2.line(frame, (0, CIZGI_2_Y), (frame.shape[1], CIZGI_2_Y), (0, 255, 255), 2)

        sonuclar = model(frame, conf=GUVEN_ESIGI, imgsz=MODEL_IMG_SIZE, verbose=False)[0]
        adaylar = []

        if sonuclar.boxes is not None:
            for kutu in sonuclar.boxes:
                cls_id = int(kutu.cls[0])
                if SADECE_ARAC_SINIFLARI and cls_id not in ARAC_SINIF_IDLERI:
                    continue
                x1, y1, x2, y2 = map(int, kutu.xyxy[0])
                w = max(1, x2 - x1)
                h = max(1, y2 - y1)
                cx = x1 + w // 2
                cy = y1 + h // 2
                adaylar.append((x1, y1, w, h, cx, cy))

        now = time.time()
        silinecek_nolar = [no for no, v in takip.items() if now - v["son_gorulme"] > KAYIP_SURESI_SN]
        for no in silinecek_nolar:
            del takip[no]

        for (x, y, w, h, cx, cy) in adaylar:
            eslesen_no = None
            en_yakin_mesafe = ESLESME_MESAFESI

            for obj_no, veri in takip.items():
                ox, oy = veri["merkez"]
                mesafe = float(np.hypot(cx - ox, cy - oy))
                if mesafe < en_yakin_mesafe:
                    en_yakin_mesafe = mesafe
                    eslesen_no = obj_no

            if eslesen_no is None:
                eslesen_no = sonraki_no
                sonraki_no += 1
                takip[eslesen_no] = {
                    "t1": None,
                    "t2": None,
                    "hiz": None,
                    "anlik_hiz": 0.0,
                    "hiz_gecmisi": [],
                    "ihlal": False,
                    "kaydedildi": False,
                    "kutu": (x, y, w, h),
                    "onceki_merkez": (cx, cy),
                    "onceki_zaman": now,
                    "merkez": (cx, cy),
                    "son_gorulme": now,
                }

            veri = takip[eslesen_no]
            onceki_cx, onceki_cy = veri["onceki_merkez"]
            sabit_kutu = kutu_yumusat(veri["kutu"], (x, y, w, h), KUTU_YUMUSATMA)
            sx, sy, sw, sh = sabit_kutu
            scx, scy = sx + sw // 2, sy + sh // 2

            # Kareler arasi anlik hiz (yumusatilmis)
            dt_kare = now - veri["onceki_zaman"]
            if dt_kare > 0.005:
                piksel_hareket = float(np.hypot(scx - onceki_cx, scy - onceki_cy))
                ham_anlik = (piksel_hareket * metre_per_piksel / dt_kare) * 3.6
                veri["hiz_gecmisi"].append(ham_anlik)
                if len(veri["hiz_gecmisi"]) > 8:
                    veri["hiz_gecmisi"].pop(0)
                veri["anlik_hiz"] = float(np.mean(veri["hiz_gecmisi"]))

            # Iki cizgi arasi kesin hiz olcumu (her iki yonde de calisir)
            if veri["t1"] is None:
                if cizgi_kesildi_mi(onceki_cy, scy, CIZGI_1_Y):
                    veri["t1"] = now
                    veri["baslangic_cizgi"] = 1
                elif cizgi_kesildi_mi(onceki_cy, scy, CIZGI_2_Y):
                    veri["t1"] = now
                    veri["baslangic_cizgi"] = 2
            elif veri["t2"] is None:
                hedef_cizgi = CIZGI_2_Y if veri.get("baslangic_cizgi") == 1 else CIZGI_1_Y
                if cizgi_kesildi_mi(onceki_cy, scy, hedef_cizgi):
                    veri["t2"] = now
                    gecen_sure = veri["t2"] - veri["t1"]
                    if gecen_sure > 0.03:
                        hiz_kmh = (GERCEK_MESAFE_METRE / gecen_sure) * 3.6
                        veri["hiz"] = hiz_kmh
                        print(f"[OLCUM] NO:{eslesen_no} | Sure: {gecen_sure:.3f}s | Hiz: {hiz_kmh:.1f} km/s")

            aktif_hiz = veri["hiz"] if veri["hiz"] is not None else veri["anlik_hiz"]
            if aktif_hiz > HIZ_LIMITI_KMH:
                veri["ihlal"] = True

            veri["kutu"] = sabit_kutu
            veri["onceki_merkez"] = (scx, scy)
            veri["onceki_zaman"] = now
            veri["merkez"] = (scx, scy)
            veri["son_gorulme"] = now

            renk = (0, 0, 255) if veri["ihlal"] else (0, 255, 0)
            cv2.rectangle(frame, (sx, sy), (sx + sw, sy + sh), renk, 2)

            etiket = f"NO:{eslesen_no} | {aktif_hiz:.1f} km/s"
            (tw, th), _ = cv2.getTextSize(etiket, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            etiket_y = max(th + 8, sy - 6)
            cv2.rectangle(frame, (sx, etiket_y - th - 6), (sx + tw + 8, etiket_y + 4), renk, -1)
            cv2.putText(frame, etiket, (sx + 4, etiket_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            if veri["ihlal"] and not veri["kaydedildi"] and aktif_hiz > 0:
                gecen = (veri["t2"] - veri["t1"]) if veri["t2"] is not None else dt_kare
                foto_yolu = ihlal_kaydet(CSV_DOSYASI, IHLAL_KLASORU, frame, eslesen_no, gecen, aktif_hiz, HIZ_LIMITI_KMH)
                veri["kaydedildi"] = True
                print(f"[IHLAL KAYDEDILDI] NO:{eslesen_no} | {aktif_hiz:.1f} km/s -> {foto_yolu}")

        cv2.imshow("Canli Radar", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()