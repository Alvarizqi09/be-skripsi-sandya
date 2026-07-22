import os
import io
import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image

# ==============================================================================
# Custom Keras Layers - CBAM (Convolutional Block Attention Module)
# Must be registered before loading the model that uses them.
# ==============================================================================

@tf.keras.utils.register_keras_serializable()
class SpatialAttention(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super(SpatialAttention, self).__init__(**kwargs)
        self.conv = tf.keras.layers.Conv2D(filters=1, kernel_size=7, strides=1, padding='same', activation='sigmoid')

    def call(self, inputs):
        avg_pool = tf.reduce_mean(inputs, axis=-1, keepdims=True)
        max_pool = tf.reduce_max(inputs, axis=-1, keepdims=True)
        concat = tf.concat([avg_pool, max_pool], axis=-1)
        return inputs * self.conv(concat)

# ==============================================================================
# App Configuration
# ==============================================================================
IMG_SIZE = (448, 448)

# ==============================================================================
# Multi-layer filtering untuk deteksi "Unidentified Object"
# Tiga lapis filter: (1) warna tanaman (HSV), (2) margin top-1 vs top-2, (3) confidence
# Jika SATU SAJA gagal -> Unidentified Object
# ==============================================================================
CONFIDENCE_THRESHOLD = 0.65    # Confidence minimum untuk dianggap valid
MARGIN_THRESHOLD = 0.12        # Selisih minimum top-1 vs top-2 (12%), kalau terlalu kecil -> model bingung
PLANT_COLOR_RATIO = 0.15       # Minimal 15% pixel dalam range warna tanaman (hijau, kuning, coklat)

# Nama kelas sesuai dataset Cassava Leaf Disease Classification
CLASS_NAMES = [
    "Cassava Bacterial Blight (CBB)",
    "Cassava Brown Streak Disease (CBSD)",
    "Cassava Green Mottle (CGM)",
    "Healthy",
    "Cassava Mosaic Disease (CMD)"
]

# Deskripsi penyakit untuk response API
DISEASE_INFO = {
    "Cassava Bacterial Blight (CBB)": {
        "description": "Penyakit hawar bakteri singkong yang disebabkan oleh bakteri Xanthomonas axonopodis pv. manihotis.",
        "symptoms": [
            "Bercak angular pada daun berwarna coklat kehitaman",
            "Layu pada pucuk tanaman",
            "Getah/eksudat bakteri pada batang",
            "Daun menguning dan gugur prematur"
        ],
        "treatment": [
            "Gunakan stek bersih dari tanaman sehat",
            "Sanitasi lahan dengan membuang sisa tanaman terinfeksi",
            "Rotasi tanaman minimal 1 tahun",
            "Aplikasi bakterisida berbahan aktif tembaga"
        ]
    },
    "Cassava Brown Streak Disease (CBSD)": {
        "description": "Penyakit coklat bergaris pada singkong yang disebabkan oleh virus Cassava brown streak virus (CBSV).",
        "symptoms": [
            "Bercak kuning kecoklatan pada daun",
            "Nekrosis coklat pada umbi",
            "Garis-garis coklat pada batang",
            "Klorosis vein pada daun muda"
        ],
        "treatment": [
            "Gunakan varietas tahan CBSD",
            "Eradikasi tanaman terinfeksi",
            "Pengendalian vektor kutu kebul (whitefly)",
            "Penanaman stek bebas virus"
        ]
    },
    "Cassava Green Mottle (CGM)": {
        "description": "Penyakit mottle hijau singkong yang menyebabkan pola mosaik hijau pada daun.",
        "symptoms": [
            "Pola mosaik hijau muda dan hijau tua pada daun",
            "Distorsi ringan pada daun",
            "Pertumbuhan terhambat pada infeksi berat",
            "Daun lebih kecil dari normal"
        ],
        "treatment": [
            "Gunakan material tanam bebas virus",
            "Buang tanaman yang terinfeksi berat",
            "Kendalikan vektor penular",
            "Tingkatkan nutrisi tanaman untuk memperkuat ketahanan"
        ]
    },
    "Cassava Mosaic Disease (CMD)": {
        "description": "Penyakit mosaik singkong yang disebabkan oleh virus Cassava mosaic virus, ditularkan oleh kutu kebul.",
        "symptoms": [
            "Mosaik kuning-hijau pada daun",
            "Daun mengecil dan berkerut",
            "Pertumbuhan tanaman kerdil",
            "Penurunan hasil panen signifikan"
        ],
        "treatment": [
            "Tanam varietas tahan CMD",
            "Gunakan stek dari tanaman bebas virus",
            "Kendalikan populasi kutu kebul (Bemisia tabaci)",
            "Roguing tanaman terinfeksi sedini mungkin"
        ]
    },
    "Healthy": {
        "description": "Daun singkong dalam kondisi sehat tanpa gejala penyakit.",
        "symptoms": [],
        "treatment": [
            "Pertahankan pemupukan yang seimbang",
            "Lakukan monitoring rutin",
            "Jaga kebersihan lahan",
            "Gunakan stek berkualitas untuk penanaman berikutnya"
        ]
    },
    "Unidentified Object": {
        "description": "Gambar yang diunggah tidak terdeteksi sebagai daun singkong. Model hanya dapat mengidentifikasi daun singkong dan penyakit-penyakitnya.",
        "symptoms": [],
        "treatment": [
            "Pastikan gambar yang diunggah adalah daun singkong",
            "Gunakan gambar dengan pencahayaan yang baik",
            "Pastikan daun terlihat jelas tanpa banyak objek lain",
            "Ambil foto dari jarak dekat agar detail daun terlihat"
        ]
    }
}

# ==============================================================================
# Load Model
# ==============================================================================
CONFIG_PATH = os.environ.get(
    "CONFIG_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
)
WEIGHTS_PATH = os.environ.get(
    "WEIGHTS_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.weights.h5")
)

# ==============================================================================
# Helper: Cek apakah gambar mengandung warna tanaman (HSV-based)
# Mencakup hijau (daun sehat), kuning (daun sakit), dan coklat (tanah/batang)
# ==============================================================================
def is_plant_image(img_array, threshold=PLANT_COLOR_RATIO):
    """
    Deteksi warna tanaman menggunakan ruang warna HSV.
    Range mencakup: hijau daun sehat, kuning daun berpenyakit, dan coklat tanah.
    """
    # img_array shape: (H, W, 3) dengan nilai RGB [0-255]
    # OpenCV pakai BGR, konversi dari RGB
    bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # Range warna tanaman: hijau, kuning, coklat muda
    lower_color = np.array([20, 40, 40])
    upper_color = np.array([100, 255, 255])

    # Mask: piksel dalam range jadi putih (255), sisanya hitam (0)
    mask = cv2.inRange(hsv, lower_color, upper_color)

    # Hitung persentase piksel tanaman
    total_pixels = img_array.shape[0] * img_array.shape[1]
    plant_ratio = cv2.countNonZero(mask) / total_pixels

    return plant_ratio >= threshold, float(plant_ratio)

print(f"Loading model config from: {CONFIG_PATH}")
print(f"Loading model weights from: {WEIGHTS_PATH}")

# Register custom objects sebelum load model
custom_objects = {
    "SpatialAttention": SpatialAttention,
}

with open(CONFIG_PATH, "r") as f:
    model_json = f.read()

model = tf.keras.models.model_from_json(model_json, custom_objects=custom_objects)
model.load_weights(WEIGHTS_PATH)
print("Model loaded successfully!")

# ==============================================================================
# Flask App
# ==============================================================================
app = Flask(__name__)
CORS(app)  # Allow all origins for development


@app.route("/", methods=["GET"])
def index():
    """Root endpoint."""
    return jsonify({
        "name": "Cassava Leaf Disease Classification API",
        "version": "1.0.0",
        "method": "EfficientNetB0 + CBAM + Oversampling",
        "endpoints": {
            "POST /predict": "Upload cassava leaf image for disease classification",
            "GET /health": "Health check",
        }
    })


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({"status": "ok", "model_loaded": True})


@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict cassava leaf disease from an uploaded image.

    Expects: multipart/form-data with 'image' field.
    Returns: JSON { predicted_class, confidence, disease_info }
    """
    # Validate request
    if "image" not in request.files:
        return jsonify({"error": "No image file provided. Use 'image' field."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    try:
        # Read and preprocess image
        image_bytes = file.read()
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img = img.resize(IMG_SIZE)

        # Convert to numpy array
        img_array = np.array(img, dtype=np.float32)
        # EfficientNet in TF2 expects inputs in [0, 255] and processes them internally.
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

        # ---- Layer 1: Cek warna tanaman (HSV) ----
        plant_ok, plant_ratio = is_plant_image(np.array(img))

        # ---- Layer 2 & 3: Run prediction + margin check ----
        predictions = model.predict(img_array)
        predicted_index = int(np.argmax(predictions[0]))
        confidence = float(np.max(predictions[0]))

        # Hitung margin top-1 vs top-2
        sorted_probs = np.sort(predictions[0])[::-1]
        margin = float(sorted_probs[0] - sorted_probs[1])

        # Tentukan alasan penolakan (untuk response)
        reject_reasons = []
        if not plant_ok:
            reject_reasons.append(f"Warna tanaman terlalu sedikit ({plant_ratio * 100:.1f}%, minimal {PLANT_COLOR_RATIO * 100:.0f}%)")
        if margin < MARGIN_THRESHOLD:
            reject_reasons.append(f"Model terlalu ragu (margin top-1 vs top-2: {margin * 100:.1f}%, minimal {MARGIN_THRESHOLD * 100:.0f}%)")
        if confidence < CONFIDENCE_THRESHOLD:
            reject_reasons.append(f"Confidence terlalu rendah ({confidence * 100:.1f}%, minimal {CONFIDENCE_THRESHOLD * 100:.0f}%)")

        # Jika ada satu saja lapis yang gagal -> Unidentified Object
        if reject_reasons:
            predicted_class = "Unidentified Object"
        else:
            predicted_class = CLASS_NAMES[predicted_index]

        # Get disease info
        disease_info = DISEASE_INFO.get(predicted_class, {})

        # Build response
        response = {
            "predicted_class": predicted_class,
            "confidence": round(confidence, 4),
            "description": disease_info.get("description", ""),
            "symptoms": disease_info.get("symptoms", []),
            "treatment": disease_info.get("treatment", []),
        }

        # Add all_probabilities
        response["all_probabilities"] = {
            CLASS_NAMES[i]: round(float(predictions[0][i]), 4)
            for i in range(len(CLASS_NAMES))
        }

        if predicted_class == "Unidentified Object":
            response["plant_ratio"] = round(plant_ratio, 4)
            response["margin"] = round(margin, 4)
            response["reject_reasons"] = reject_reasons
            response["message"] = (
                f"Gambar tidak terdeteksi sebagai daun singkong. "
                f"Alasan: {'; '.join(reject_reasons)}. "
                f"Silakan upload gambar daun singkong yang jelas."
            )
        elif predicted_class == "Healthy":
            response["message"] = f"Daun singkong terdeteksi sehat dengan tingkat keyakinan {confidence * 100:.2f}%"
        else:
            response["message"] = f"Terdeteksi penyakit {predicted_class} dengan tingkat keyakinan {confidence * 100:.2f}%"

        return jsonify(response)

    except Exception as e:
        return jsonify({
            "error": f"Failed to process image: {str(e)}",
            "predicted_class": "Error",
            "message": "Gagal memproses gambar. Silakan coba lagi."
        }), 500


# ==============================================================================
# Entry Point
# ==============================================================================
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    print(f"Starting server on port {port}...")
    app.run(host="127.0.0.1", port=port, debug=debug)
