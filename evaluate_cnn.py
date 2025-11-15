import matplotlib
matplotlib.use("TkAgg")

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

MODEL_PATH = "cnn_scratch_model.h5"
VAL_DIR = "data/RDD2020/processed/val"
IMG_SIZE = 128
BATCH_SIZE = 32

# Sonuç klasörü
os.makedirs("results", exist_ok=True)

# 1) Modeli yükle
model = load_model(MODEL_PATH)
print("Model yüklendi:", MODEL_PATH)

# 2) Validation görüntülerini oku
val_gen = ImageDataGenerator(rescale=1./255)

val_loader = val_gen.flow_from_directory(
    VAL_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

# 3) Tahmin yap
pred_probs = model.predict(val_loader)
pred_classes = np.argmax(pred_probs, axis=1)
true_classes = val_loader.classes

# Sınıf isimleri
class_labels = list(val_loader.class_indices.keys())

# 4) Confusion Matrix
cm = confusion_matrix(true_classes, pred_classes)

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_labels,
            yticklabels=class_labels)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix - CNN")

# MATRİKSİ KAYDET
plt.savefig("results/cnn_confusion_matrix.png")
print("Confusion Matrix kaydedildi: results/cnn_confusion_matrix.png")

plt.show()

# 5) Classification Report
report_text = classification_report(true_classes, pred_classes, target_names=class_labels)
print("\n=== Classification Report ===")
print(report_text)

# RAPORU DOSYAYA KAYDET
with open("results/cnn_classification_report.txt", "w") as f:
    f.write(report_text)

print("Classification report kaydedildi: results/cnn_classification_report.txt")






























# /home/kolaysoft/PycharmProjects/RoadDamage/.venv/bin/python /home/kolaysoft/PycharmProjects/RoadDamage/evaluate_cnn.py
# 2025-11-14 00:24:20.277508: I external/local_xla/xla/tsl/cuda/cudart_stub.cc:31] Could not find cuda drivers on your machine, GPU will not be used.
# 2025-11-14 00:24:20.355423: I tensorflow/core/platform/cpu_feature_guard.cc:210] This TensorFlow binary is optimized to use available CPU instructions in performance-critical operations.
# To enable the following instructions: AVX2 FMA, in other operations, rebuild TensorFlow with the appropriate compiler flags.
# 2025-11-14 00:24:21.625760: I external/local_xla/xla/tsl/cuda/cudart_stub.cc:31] Could not find cuda drivers on your machine, GPU will not be used.
# 2025-11-14 00:24:21.846347: E external/local_xla/xla/stream_executor/cuda/cuda_platform.cc:51] failed call to cuInit: INTERNAL: CUDA error: Failed call to cuInit: UNKNOWN ERROR (303)
# WARNING:absl:Compiled the loaded model, but the compiled metrics have yet to be built. `model.compile_metrics` will be empty until you train or evaluate the model.
# Model yüklendi: cnn_scratch_model.h5
# Found 1876 images belonging to 4 classes.
# 2025-11-14 00:24:22.473557: W external/local_xla/xla/tsl/framework/cpu_allocator_impl.cc:84] Allocation of 65028096 exceeds 10% of free system memory.
#  1/59 ━━━━━━━━━━━━━━━━━━━━ 13s 231ms/step2025-11-14 00:24:22.575428: W external/local_xla/xla/tsl/framework/cpu_allocator_impl.cc:84] Allocation of 65028096 exceeds 10% of free system memory.
#  2/59 ━━━━━━━━━━━━━━━━━━━━ 6s 107ms/step 2025-11-14 00:24:22.715804: W external/local_xla/xla/tsl/framework/cpu_allocator_impl.cc:84] Allocation of 65028096 exceeds 10% of free system memory.
#  3/59 ━━━━━━━━━━━━━━━━━━━━ 5s 102ms/step2025-11-14 00:24:22.814969: W external/local_xla/xla/tsl/framework/cpu_allocator_impl.cc:84] Allocation of 65028096 exceeds 10% of free system memory.
#  4/59 ━━━━━━━━━━━━━━━━━━━━ 5s 101ms/step2025-11-14 00:24:22.926466: W external/local_xla/xla/tsl/framework/cpu_allocator_impl.cc:84] Allocation of 65028096 exceeds 10% of free system memory.
# 59/59 ━━━━━━━━━━━━━━━━━━━━ 7s 112ms/step
#
# === Classification Report ===
#               precision    recall  f1-score   support
#
#          D00       0.56      0.43      0.49       541
#          D10       0.00      0.00      0.00       128
#          D20       0.54      0.84      0.66       797
#          D40       0.63      0.32      0.42       410
#
#     accuracy                           0.55      1876
#    macro avg       0.43      0.40      0.39      1876
# weighted avg       0.53      0.55      0.51      1876
#
# /home/kolaysoft/PycharmProjects/RoadDamage/.venv/lib/python3.12/site-packages/sklearn/metrics/_classification.py:1731: UndefinedMetricWarning: Precision is ill-defined and being set to 0.0 in labels with no predicted samples. Use `zero_division` parameter to control this behavior.
#   _warn_prf(average, modifier, f"{metric.capitalize()} is", result.shape[0])
# /home/kolaysoft/PycharmProjects/RoadDamage/.venv/lib/python3.12/site-packages/sklearn/metrics/_classification.py:1731: UndefinedMetricWarning: Precision is ill-defined and being set to 0.0 in labels with no predicted samples. Use `zero_division` parameter to control this behavior.
#   _warn_prf(average, modifier, f"{metric.capitalize()} is", result.shape[0])
# /home/kolaysoft/PycharmProjects/RoadDamage/.venv/lib/python3.12/site-packages/sklearn/metrics/_classification.py:1731: UndefinedMetricWarning: Precision is ill-defined and being set to 0.0 in labels with no predicted samples. Use `zero_division` parameter to control this behavior.
#   _warn_prf(average, modifier, f"{metric.capitalize()} is", result.shape[0])
#
# Process finished with exit code 0














# /home/kolaysoft/PycharmProjects/RoadDamage/.venv/bin/python /home/kolaysoft/PycharmProjects/RoadDamage/evaluate_cnn.py
# 2025-11-14 00:28:12.250622: I external/local_xla/xla/tsl/cuda/cudart_stub.cc:31] Could not find cuda drivers on your machine, GPU will not be used.
# 2025-11-14 00:28:12.356620: I tensorflow/core/platform/cpu_feature_guard.cc:210] This TensorFlow binary is optimized to use available CPU instructions in performance-critical operations.
# To enable the following instructions: AVX2 FMA, in other operations, rebuild TensorFlow with the appropriate compiler flags.
# 2025-11-14 00:28:14.453265: I external/local_xla/xla/tsl/cuda/cudart_stub.cc:31] Could not find cuda drivers on your machine, GPU will not be used.
# 2025-11-14 00:28:14.810927: E external/local_xla/xla/stream_executor/cuda/cuda_platform.cc:51] failed call to cuInit: INTERNAL: CUDA error: Failed call to cuInit: UNKNOWN ERROR (303)
# WARNING:absl:Compiled the loaded model, but the compiled metrics have yet to be built. `model.compile_metrics` will be empty until you train or evaluate the model.
# Model yüklendi: cnn_scratch_model.h5
# Found 1876 images belonging to 4 classes.
# 59/59 ━━━━━━━━━━━━━━━━━━━━ 7s 112ms/step
# Confusion Matrix kaydedildi: results/cnn_confusion_matrix.png
# /home/kolaysoft/PycharmProjects/RoadDamage/.venv/lib/python3.12/site-packages/sklearn/metrics/_classification.py:1731: UndefinedMetricWarning: Precision is ill-defined and being set to 0.0 in labels with no predicted samples. Use `zero_division` parameter to control this behavior.
#   _warn_prf(average, modifier, f"{metric.capitalize()} is", result.shape[0])
# /home/kolaysoft/PycharmProjects/RoadDamage/.venv/lib/python3.12/site-packages/sklearn/metrics/_classification.py:1731: UndefinedMetricWarning: Precision is ill-defined and being set to 0.0 in labels with no predicted samples. Use `zero_division` parameter to control this behavior.
#   _warn_prf(average, modifier, f"{metric.capitalize()} is", result.shape[0])
# /home/kolaysoft/PycharmProjects/RoadDamage/.venv/lib/python3.12/site-packages/sklearn/metrics/_classification.py:1731: UndefinedMetricWarning: Precision is ill-defined and being set to 0.0 in labels with no predicted samples. Use `zero_division` parameter to control this behavior.
#   _warn_prf(average, modifier, f"{metric.capitalize()} is", result.shape[0])
#
# === Classification Report ===
#               precision    recall  f1-score   support
#
#          D00       0.56      0.43      0.49       541
#          D10       0.00      0.00      0.00       128
#          D20       0.54      0.84      0.66       797
#          D40       0.63      0.32      0.42       410
#
#     accuracy                           0.55      1876
#    macro avg       0.43      0.40      0.39      1876
# weighted avg       0.53      0.55      0.51      1876
#
# Classification report kaydedildi: results/cnn_classification_report.txt
#
# Process finished with exit code 0







