import os
import xml.etree.ElementTree as ET
import shutil
from glob import glob

# Kaynak klasör
BASE = "data/RDD2020/train"

# Hedef klasör
OUT_TRAIN = "data/RDD2020/processed/train"
OUT_VAL   = "data/RDD2020/processed/val"

# Split klasörleri (daha önce oluşturduk)
SPLIT_TRAIN = "data/RDD2020/processed/train"
SPLIT_VAL   = "data/RDD2020/processed/val"

# Sınıf isimleri
CLASSES = ["D00", "D10", "D20", "D40"]

# Hedef klasörleri oluştur
for cls in CLASSES:
    os.makedirs(os.path.join(OUT_TRAIN, cls), exist_ok=True)
    os.makedirs(os.path.join(OUT_VAL, cls), exist_ok=True)

def get_label_from_xml(xml_path):
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        name = root.find("object").find("name").text
        return name
    except:
        return None

def move_by_label(src_folder, dest_folder):
    images = glob(os.path.join(src_folder, "*.jpg"))
    print(f"{src_folder} → {len(images)} adet görüntü işlenecek.")

    for img in images:
        filename = os.path.basename(img)
        name_without_ext = filename.replace(".jpg", "")
        xml_path = find_xml_for_image(name_without_ext)

        if xml_path:
            label = get_label_from_xml(xml_path)
            if label in CLASSES:
                shutil.copy(img, os.path.join(dest_folder, label, filename))
            else:
                print("Bilinmeyen sınıf:", label, xml_path)

def find_xml_for_image(name):
    # Czech, India, Japan klasörlerinin hepsini ara
    countries = ["Czech", "India", "Japan"]
    for c in countries:
        xml_candidate = f"data/RDD2020/train/{c}/annotations/xmls/{name}.xml"
        if os.path.exists(xml_candidate):
            return xml_candidate
    return None


print("=== TRAIN SET SINIFLANDIRILIYOR ===")
move_by_label(SPLIT_TRAIN, OUT_TRAIN)

print("=== VAL SET SINIFLANDIRILIYOR ===")
move_by_label(SPLIT_VAL, OUT_VAL)

print("Bitti!")
