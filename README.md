# alokjamal708.github.io

"""
Efek Kamera Blur ala Tren TikTok
---------------------------------
Kamera akan BLUR saat kamu mengangkat 2 jari (index + tengah),
dan kembali NORMAL saat tidak ada gestur itu terdeteksi.

Cara install dependency:
    pip install opencv-python mediapipe

Cara jalankan:
    python finger_blur_effect.py

Tekan 'q' untuk keluar.
"""

import cv2
import mediapipe as mp
import numpy as np

# ---------- Konfigurasi ----------
CAM_INDEX = 0          # ganti kalau webcam kamu bukan index 0
MAX_BLUR = 35           # tingkat maksimal blur (kernel size, harus ganjil)
BLUR_SPEED = 0.15       # kecepatan transisi blur (0-1), makin besar makin cepat
TARGET_FINGER_COUNT = 2 # jumlah jari yang harus terangkat buat trigger blur

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# landmark id ujung tiap jari (thumb, index, middle, ring, pinky)
FINGER_TIPS = [4, 8, 12, 16, 20]


def count_fingers(hand_landmarks, handedness_label):
    """Hitung berapa jari yang terangkat pada satu tangan."""
    lm = hand_landmarks.landmark
    fingers_up = 0

    # Ibu jari: cek posisi horizontal, beda arah tergantung tangan kiri/kanan
    if handedness_label == "Right":
        if lm[FINGER_TIPS[0]].x < lm[FINGER_TIPS[0] - 1].x:
            fingers_up += 1
    else:
        if lm[FINGER_TIPS[0]].x > lm[FINGER_TIPS[0] - 1].x:
            fingers_up += 1

    # 4 jari lainnya: cek posisi vertikal (tip lebih tinggi/atas dari sendi bawahnya)
    for tip_id in FINGER_TIPS[1:]:
        if lm[tip_id].y < lm[tip_id - 2].y:
            fingers_up += 1

    return fingers_up


def main():
    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        print("Tidak bisa membuka kamera. Cek CAM_INDEX kamu.")
        return

    current_blur = 0.0  # nilai blur berjalan (untuk transisi halus)

    with mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    ) as hands:

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)  # efek cermin biar natural
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            total_fingers = 0
            if result.multi_hand_landmarks and result.multi_handedness:
                for hand_landmarks, handedness in zip(
                    result.multi_hand_landmarks, result.multi_handedness
                ):
                    label = handedness.classification[0].label
                    total_fingers += count_fingers(hand_landmarks, label)

                    # gambar landmark tangan (opsional, buat debug/visual)
                    mp_draw.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                    )

            trigger = total_fingers == TARGET_FINGER_COUNT

            # target blur: MAX_BLUR kalau trigger, 0 kalau tidak
            target_blur = MAX_BLUR if trigger else 0
            # transisi halus (lerp) biar blur-nya smooth, bukan langsung "jeglek"
            current_blur += (target_blur - current_blur) * BLUR_SPEED

            output = frame
            if current_blur >= 1:
                k = int(current_blur)
                if k % 2 == 0:
                    k += 1  # kernel gaussian blur harus ganjil
                output = cv2.GaussianBlur(frame, (k, k), 0)

            # teks status di pojok kiri atas
            status_text = "BLUR AKTIF ✌️" if trigger else "Normal"
            color = (60, 60, 255) if trigger else (60, 200, 60)
            cv2.putText(
                output, status_text, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA
            )

            cv2.imshow("Blur 2 Jari - tekan 'q' untuk keluar", output)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
    
