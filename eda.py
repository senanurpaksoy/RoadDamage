import matplotlib
matplotlib.use("TkAgg")

import cv2
import matplotlib.pyplot as plt
import numpy as np
import glob
import os


print("OpenCV versiyonu:", cv2.__version__)
print("NumPy versiyonu:", np.__version__)

# Matplotlib basit test
x = [1, 2, 3]
y = [1, 4, 9]
plt.plot(x, y)
plt.title("Test Grafik")
plt.show()
print("\n--- RDD2020 - Görsel Okuma Testi ---")

base_folder = "data/RDD2020/train"

# Ülkelerden birini seçelim
countries = ["Czech", "India", "Japan"]
for country in countries:
    country_path = os.path.join(base_folder, country)
    image_folder = os.path.join(country_path, "images")

    if os.path.exists(image_folder):
        image_paths = glob.glob(os.path.join(image_folder, "*.jpg"))
        if len(image_paths) > 0:
            print(f"{country} klasöründen ilk görüntü: {image_paths[0]}")

            img_bgr = cv2.imread(image_paths[0])
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            plt.imshow(img_rgb)
            plt.title(f"{country} - İlk Görsel")
            plt.axis("off")
            plt.show()

            break  # Bir görüntü gösterdik, çıkabiliriz!
        else:
            print(f"{country} içinde görüntü bulunamadı.")
    else:
        print(f"{image_folder} klasörü yok.")
