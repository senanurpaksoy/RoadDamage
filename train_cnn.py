import matplotlib
matplotlib.use("TkAgg")

import os
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ✔ DOĞRU DİZİNLER
TRAIN_DIR = "data/RDD2020/processed/train"
VAL_DIR   = "data/RDD2020/processed/val"

IMG_SIZE = 128
BATCH_SIZE = 32

# ----------------------------------------------------
# 1) Veri yükleyiciler (artık class_mode='categorical')
# ----------------------------------------------------
train_gen = ImageDataGenerator(
    rescale=1./255,
    horizontal_flip=True,
    zoom_range=0.2,
)

val_gen = ImageDataGenerator(rescale=1./255)

train_loader = train_gen.flow_from_directory(
    directory=TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True
)

val_loader = val_gen.flow_from_directory(
    directory=VAL_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

# ----------------------------------------------------
# 2) Basit CNN Modeli
# ----------------------------------------------------
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(4, activation='softmax')   # 4 sınıf ✔
])

model.compile(
    optimizer=Adam(learning_rate=0.0005),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ----------------------------------------------------
# 3) Eğitim
# ----------------------------------------------------
history = model.fit(
    train_loader,
    validation_data=val_loader,
    epochs=10
)

# ----------------------------------------------------
# 4) Grafikler
# ----------------------------------------------------
plt.figure(figsize=(8,5))
plt.plot(history.history['accuracy'], label="Train Accuracy")
plt.plot(history.history['val_accuracy'], label="Val Accuracy")
plt.legend()
plt.title("CNN Accuracy")

os.makedirs("results", exist_ok=True)

# ⚠ EN KRİTİK KISIM → önce savefig, sonra close, en sonda show
plt.savefig("results/cnn_accuracy_graph.png", dpi=300, bbox_inches="tight")
plt.close()

print("Grafik kaydedildi: results/cnn_accuracy_graph.png")

# (İstersen gösterirsin)
plt.figure(figsize=(8,5))
plt.plot(history.history['accuracy'], label="Train Accuracy")
plt.plot(history.history['val_accuracy'], label="Val Accuracy")
plt.legend()
plt.title("CNN Accuracy")
plt.show()

# ----------------------------------------------------
# 5) Model kaydet
# ----------------------------------------------------
model.save("cnn_scratch_model.h5")
print("Model kaydedildi: cnn_scratch_model.h5")










































#
# /home/kolaysoft/PycharmProjects/RoadDamage/.venv/bin/python /home/kolaysoft/PycharmProjects/RoadDamage/train_cnn.py
# 2025-11-14 00:06:43.851592: I external/local_xla/xla/tsl/cuda/cudart_stub.cc:31] Could not find cuda drivers on your machine, GPU will not be used.
# 2025-11-14 00:06:43.956424: I tensorflow/core/platform/cpu_feature_guard.cc:210] This TensorFlow binary is optimized to use available CPU instructions in performance-critical operations.
# To enable the following instructions: AVX2 FMA, in other operations, rebuild TensorFlow with the appropriate compiler flags.
# 2025-11-14 00:06:46.241804: I external/local_xla/xla/tsl/cuda/cudart_stub.cc:31] Could not find cuda drivers on your machine, GPU will not be used.
# Found 7816 images belonging to 4 classes.
# Found 1876 images belonging to 4 classes.
# /home/kolaysoft/PycharmProjects/RoadDamage/.venv/lib/python3.12/site-packages/keras/src/layers/convolutional/base_conv.py:113: UserWarning: Do not pass an `input_shape`/`input_dim` argument to a layer. When using Sequential models, prefer using an `Input(shape)` object as the first layer in the model instead.
#   super().__init__(activity_regularizer=activity_regularizer, **kwargs)
# 2025-11-14 00:06:47.856395: E external/local_xla/xla/stream_executor/cuda/cuda_platform.cc:51] failed call to cuInit: INTERNAL: CUDA error: Failed call to cuInit: UNKNOWN ERROR (303)
# Model: "sequential"
# ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
# ┃ Layer (type)                    ┃ Output Shape           ┃       Param # ┃
# ┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
# │ conv2d (Conv2D)                 │ (None, 126, 126, 32)   │           896 │
# ├─────────────────────────────────┼────────────────────────┼───────────────┤
# │ max_pooling2d (MaxPooling2D)    │ (None, 63, 63, 32)     │             0 │
# ├─────────────────────────────────┼────────────────────────┼───────────────┤
# │ conv2d_1 (Conv2D)               │ (None, 61, 61, 64)     │        18,496 │
# ├─────────────────────────────────┼────────────────────────┼───────────────┤
# │ max_pooling2d_1 (MaxPooling2D)  │ (None, 30, 30, 64)     │             0 │
# ├─────────────────────────────────┼────────────────────────┼───────────────┤
# │ conv2d_2 (Conv2D)               │ (None, 28, 28, 128)    │        73,856 │
# ├─────────────────────────────────┼────────────────────────┼───────────────┤
# │ max_pooling2d_2 (MaxPooling2D)  │ (None, 14, 14, 128)    │             0 │
# ├─────────────────────────────────┼────────────────────────┼───────────────┤
# │ flatten (Flatten)               │ (None, 25088)          │             0 │
# ├─────────────────────────────────┼────────────────────────┼───────────────┤
# │ dense (Dense)                   │ (None, 128)            │     3,211,392 │
# ├─────────────────────────────────┼────────────────────────┼───────────────┤
# │ dropout (Dropout)               │ (None, 128)            │             0 │
# ├─────────────────────────────────┼────────────────────────┼───────────────┤
# │ dense_1 (Dense)                 │ (None, 4)              │           516 │
# └─────────────────────────────────┴────────────────────────┴───────────────┘
#  Total params: 3,305,156 (12.61 MB)
#  Trainable params: 3,305,156 (12.61 MB)
#  Non-trainable params: 0 (0.00 B)
# Epoch 1/10
# 2025-11-14 00:06:49.970913: W external/local_xla/xla/tsl/framework/cpu_allocator_impl.cc:84] Allocation of 65028096 exceeds 10% of free system memory.
# 2025-11-14 00:06:50.240482: W external/local_xla/xla/tsl/framework/cpu_allocator_impl.cc:84] Allocation of 65028096 exceeds 10% of free system memory.
# 2025-11-14 00:06:50.318119: W external/local_xla/xla/tsl/framework/cpu_allocator_impl.cc:84] Allocation of 65028096 exceeds 10% of free system memory.
#   1/245 ━━━━━━━━━━━━━━━━━━━━ 7:28 2s/step - accuracy: 0.2188 - loss: 1.36462025-11-14 00:06:50.537387: W external/local_xla/xla/tsl/framework/cpu_allocator_impl.cc:84] Allocation of 65028096 exceeds 10% of free system memory.
#   2/245 ━━━━━━━━━━━━━━━━━━━━ 1:13 302ms/step - accuracy: 0.2578 - loss: 1.48522025-11-14 00:06:50.654661: W external/local_xla/xla/tsl/framework/cpu_allocator_impl.cc:84] Allocation of 65028096 exceeds 10% of free system memory.
# 245/245 ━━━━━━━━━━━━━━━━━━━━ 84s 336ms/step - accuracy: 0.4798 - loss: 1.1824 - val_accuracy: 0.4654 - val_loss: 1.2100
# Epoch 2/10
# 245/245 ━━━━━━━━━━━━━━━━━━━━ 83s 340ms/step - accuracy: 0.5099 - loss: 1.1429 - val_accuracy: 0.4947 - val_loss: 1.1338
# Epoch 3/10
# 245/245 ━━━━━━━━━━━━━━━━━━━━ 83s 336ms/step - accuracy: 0.5209 - loss: 1.1217 - val_accuracy: 0.5128 - val_loss: 1.1153
# Epoch 4/10
# 245/245 ━━━━━━━━━━━━━━━━━━━━ 82s 336ms/step - accuracy: 0.5356 - loss: 1.0957 - val_accuracy: 0.5149 - val_loss: 1.1190
# Epoch 5/10
# 245/245 ━━━━━━━━━━━━━━━━━━━━ 83s 339ms/step - accuracy: 0.5409 - loss: 1.0790 - val_accuracy: 0.5165 - val_loss: 1.0917
# Epoch 6/10
# 245/245 ━━━━━━━━━━━━━━━━━━━━ 83s 337ms/step - accuracy: 0.5567 - loss: 1.0572 - val_accuracy: 0.5165 - val_loss: 1.0980
# Epoch 7/10
# 245/245 ━━━━━━━━━━━━━━━━━━━━ 80s 328ms/step - accuracy: 0.5599 - loss: 1.0422 - val_accuracy: 0.5346 - val_loss: 1.0695
# Epoch 8/10
# 245/245 ━━━━━━━━━━━━━━━━━━━━ 81s 329ms/step - accuracy: 0.5659 - loss: 1.0332 - val_accuracy: 0.5453 - val_loss: 1.0546
# Epoch 9/10
# 245/245 ━━━━━━━━━━━━━━━━━━━━ 82s 333ms/step - accuracy: 0.5728 - loss: 1.0160 - val_accuracy: 0.5437 - val_loss: 1.0641
# Epoch 10/10
# 245/245 ━━━━━━━━━━━━━━━━━━━━ 83s 338ms/step - accuracy: 0.5819 - loss: 0.9963 - val_accuracy: 0.5533 - val_loss: 1.0440
# WARNING:absl:You are saving your model as an HDF5 file via `model.save()` or `keras.saving.save_model(model)`. This file format is considered legacy. We recommend using instead the native Keras format, e.g. `model.save('my_model.keras')` or `keras.saving.save_model(model, 'my_model.keras')`.
# Model kaydedildi: cnn_scratch_model.h5
#
# Process finished with exit code 0
