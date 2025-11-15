import os
import glob
import shutil
from sklearn.model_selection import train_test_split

# Ana klasör
BASE = "data/RDD2020/train"

# Yeni klasörler
TRAIN_OUT = "data/RDD2020/processed/train"
VAL_OUT   = "data/RDD2020/processed/val"

# Klasörleri oluştur
os.makedirs(TRAIN_OUT, exist_ok=True)
os.makedirs(VAL_OUT, exist_ok=True)

all_images = []

# Czech, India, Japan klasörlerini tara
countries = ["Czech", "India", "Japan"]

for country in countries:
    img_dir = os.path.join(BASE, country, "images")
    if os.path.exists(img_dir):
        imgs = glob.glob(os.path.join(img_dir, "*.jpg"))
        all_images.extend(imgs)

print("Toplam görüntü sayısı:", len(all_images))

# Veri setini %80 train / %20 validation olarak ayır
train_imgs, val_imgs = train_test_split(
    all_images,
    test_size=0.2,
    random_state=42
)

print("Train:", len(train_imgs))
print("Validation:", len(val_imgs))

# Dosyaları kopyala
def copy_files(file_list, target_dir):
    for src in file_list:
        fname = os.path.basename(src)
        shutil.copy(src, os.path.join(target_dir, fname))

copy_files(train_imgs, TRAIN_OUT)
copy_files(val_imgs, VAL_OUT)

print("İşlem tamamlandı.")
