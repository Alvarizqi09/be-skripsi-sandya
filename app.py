import os
import io
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image

# ==============================================================================
# Custom Keras Layers - CBAM (Convolutional Block Attention Module)
# Must be registered before loading the model that uses them.
# ==============================================================================

class ChannelAttention(tf.keras.layers.Layer):
    """Channel Attention Module - bagian dari CBAM.
    Menggunakan Global Average Pooling dan Global Max Pooling
    untuk menghasilkan attention map pada dimensi channel."""
    
    def __init__(self, ratio=8, **kwargs):
        super(ChannelAttention, self).__init__(**kwargs)
        self.ratio = ratio

    def build(self, input_shape):
        channel = input_shape[-1]
        self.shared_dense = tf.keras.layers.Dense(
            channel // self.ratio, activation='relu',
            kernel_initializer='he_normal',
            kernel_regularizer=tf.keras.regularizers.l2(1e-4)
        )
        self.shared_fc = tf.keras.layers.Dense(
            channel, activation='sigmoid',
            kernel_initializer='he_normal'
        )
        super(ChannelAttention, self).build(input_shape)

    def call(self, x):
        avg_pool = tf.keras.layers.GlobalAveragePooling2D()(x)
        max_pool = tf.keras.layers.GlobalMaxPooling2D()(x)
        avg_dense = self.shared_dense(avg_pool)
        max_dense = self.shared_dense(max_pool)
        avg_out = self.shared_fc(avg_dense)
        max_out = self.shared_fc(max_dense)
        cbam_feature = tf.keras.layers.Add()([avg_out, max_out])
        cbam_feature = tf.keras.layers.Reshape((1, 1, -1))(cbam_feature)
        return tf.keras.layers.Multiply()([x, cbam_feature])

    def get_config(self):
        config = super(ChannelAttention, self).get_config()
        config.update({"ratio": self.ratio})
        return config


class SpatialAttention(tf.keras.layers.Layer):
    """Spatial Attention Module - bagian dari CBAM.
    Menggunakan average pooling dan max pooling pada dimensi channel
    untuk menghasilkan attention map pada dimensi spasial."""
    
    def __init__(self, **kwargs):
        super(SpatialAttention, self).__init__(**kwargs)

    def build(self, input_shape):
        self.concat = tf.keras.layers.Concatenate(axis=-1)
        self.conv = tf.keras.layers.Conv2D(
            1, kernel_size=7, padding='same', activation='sigmoid',
            kernel_initializer='he_normal'
        )
        super(SpatialAttention, self).build(input_shape)

    def call(self, x):
        avg_pool = tf.keras.backend.mean(x, axis=-1, keepdims=True)
        max_pool = tf.keras.backend.max(x, axis=-1, keepdims=True)
        concat = self.concat([avg_pool, max_pool])
        cbam_feature = self.conv(concat)
        return tf.keras.layers.Multiply()([x, cbam_feature])

    def get_config(self):
        config = super(SpatialAttention, self).get_config()
        return config


# ==============================================================================
# App Configuration
# ==============================================================================
IMG_SIZE = (224, 224)

# Nama kelas sesuai dataset Cassava Leaf Disease Classification
CLASS_NAMES = [
    "Cassava Bacterial Blight (CBB)",
    "Cassava Brown Streak Disease (CBSD)",
    "Cassava Green Mottle (CGM)",
    "Cassava Mosaic Disease (CMD)",
    "Healthy",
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
    }
}

# ==============================================================================
# Load Model
# ==============================================================================
MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "cassava_efficientnetb0_cbam.keras")
)

print(f"Loading model from: {MODEL_PATH}")

# Register custom objects sebelum load model
custom_objects = {
    "ChannelAttention": ChannelAttention,
    "SpatialAttention": SpatialAttention,
}

model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects=custom_objects,
    compile=False,  # Skip optimizer loading — kita hanya butuh inference
)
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

        # Convert to numpy array dan preprocess sesuai EfficientNet
        img_array = np.array(img, dtype=np.float32)
        img_array = tf.keras.applications.efficientnet.preprocess_input(img_array)
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

        # Run prediction
        predictions = model.predict(img_array)
        predicted_index = int(np.argmax(predictions[0]))
        confidence = float(np.max(predictions[0]))

        # Get class name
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
            "all_probabilities": {
                CLASS_NAMES[i]: round(float(predictions[0][i]), 4)
                for i in range(len(CLASS_NAMES))
            }
        }

        # Add message
        if predicted_class == "Healthy":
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
    app.run(host="0.0.0.0", port=port, debug=debug)
