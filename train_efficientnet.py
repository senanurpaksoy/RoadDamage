import os
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam

# Dizinler
TRAIN_DIR = "data/RDD2020/processed/train"
VAL_DIR = "data/RDD2020/processed/val"
IMG_SIZE = 224
BATCH_SIZE = 32

# Veri yükleyiciler
train_gen = ImageDataGenerator(rescale=1./255)
val_gen = ImageDataGenerator(rescale=1./255)

train_loader = train_gen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True
)

val_loader = val_gen.flow_from_directory(
    VAL_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

# EfficientNetB0 tabanı
base_model = EfficientNetB0(include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3), weights="imagenet")
base_model.trainable = False  # ilk aşamada dondur

# Model
model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dropout(0.3),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(4, activation='softmax')
])

model.compile(optimizer=Adam(1e-4), loss="categorical_crossentropy", metrics=["accuracy"])
model.summary()

# Eğitim
history = model.fit(
    train_loader,
    validation_data=val_loader,
    epochs=10
)

# Sonuç klasörü
os.makedirs("results", exist_ok=True)

# Grafik kaydet
plt.figure()
plt.plot(history.history["accuracy"], label="Train Acc")
plt.plot(history.history["val_accuracy"], label="Val Acc")
plt.title("EfficientNetB0 Accuracy")
plt.legend()
plt.savefig("results/efficientnet_accuracy.png")
plt.close()

# Model kaydet
model.save("efficientnet_model.h5")
print("EfficientNetB0 model kaydedildi: efficientnet_model.h5")
