from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
import io
import sys
import types
from functools import wraps
from PIL import Image


def _patch_keras_engine_module():
    """Alias deprecated keras.src.engine.* modules when running on Keras 3."""
    try:
        import keras.src.models.functional as functional_mod  # type: ignore
    except Exception:  # pragma: no cover - only runs on incompatible installs
        return

    try:
        import importlib
        importlib.import_module("keras.src.engine.functional")
        return  # Old path already available; nothing to patch.
    except ModuleNotFoundError:
        pass

    engine_pkg_name = "keras.src.engine"
    engine_pkg = sys.modules.get(engine_pkg_name)
    if engine_pkg is None:
        engine_pkg = types.ModuleType(engine_pkg_name)
        sys.modules[engine_pkg_name] = engine_pkg

    sys.modules[f"{engine_pkg_name}.functional"] = functional_mod
    setattr(engine_pkg, "functional", functional_mod)


def _patch_batch_norm_axis():
    """Allow legacy configs that encode axis as a list (e.g., [3])."""
    try:
        from keras.layers import BatchNormalization
    except Exception:  # pragma: no cover
        return

    original_init = BatchNormalization.__init__

    if getattr(BatchNormalization, "_legacy_axis_patch", False):
        return

    @wraps(original_init)
    def patched_init(self, *args, **kwargs):
        axis = kwargs.get("axis")
        if isinstance(axis, (list, tuple)) and len(axis) == 1:
            kwargs["axis"] = axis[0]
        return original_init(self, *args, **kwargs)

    BatchNormalization.__init__ = patched_init  # type: ignore[assignment]
    BatchNormalization._legacy_axis_patch = True  # type: ignore[attr-defined]


def _patch_depthwise_groups():
    """Ignore the legacy `groups` kwarg that old H5 exports include."""
    try:
        from keras.layers import DepthwiseConv2D
    except Exception:  # pragma: no cover
        return

    original_init = DepthwiseConv2D.__init__

    if getattr(DepthwiseConv2D, "_legacy_groups_patch", False):
        return

    @wraps(original_init)
    def patched_init(self, *args, **kwargs):
        kwargs.pop("groups", None)
        return original_init(self, *args, **kwargs)

    DepthwiseConv2D.__init__ = patched_init  # type: ignore[assignment]
    DepthwiseConv2D._legacy_groups_patch = True  # type: ignore[attr-defined]


def _patch_layer_batch_shape():
    """Map legacy batch_input_shape -> batch_shape for all layers."""
    try:
        from keras.layers import Layer
    except Exception:  # pragma: no cover
        return

    original_init = Layer.__init__

    if getattr(Layer, "_legacy_batch_shape_patch", False):
        return

    @wraps(original_init)
    def patched_init(self, *args, **kwargs):
        kwargs.pop("batch_input_shape", None)
        kwargs.pop("batch_shape", None)
        return original_init(self, *args, **kwargs)

    Layer.__init__ = patched_init  # type: ignore[assignment]
    Layer._legacy_batch_shape_patch = True  # type: ignore[attr-defined]


_patch_keras_engine_module()
_patch_batch_norm_axis()
_patch_depthwise_groups()
_patch_layer_batch_shape()

app = Flask(__name__)
CORS(app)

CATBREED_MODEL_PATH = "techmachine/model.h5"

catbreed_model = tf.keras.models.load_model(CATBREED_MODEL_PATH)

labels = [
    "Ras Abyssinian",
    "Ras American Bobtail",
    "Ras American Shorthair",
    "Ras Bengal",
    "Ras Birman",
    "Ras Bombay",
    "Ras British Shorthair",
    "Ras Egyptian Mau",
    "Ras Maine Coon",
    "Ras Persian",
    "Ras Ragdoll",
    "Ras Russian Blue",
    "Ras Siamese",
    "Ras Sphynx",
    "Ras Tuxedo"
]

@app.route('/')
def index():
    return "Hello, World!"

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    try:
        image = Image.open(io.BytesIO(file.read()))
        image = image.resize((224, 224))
        image_array = np.asarray(image)
        if image_array.shape[-1] == 4:
            image_array = image_array[..., :3]
        normalized_image_array = (image_array.astype(np.float32) / 255.0).reshape(1, 224, 224, 3)

        prediction = catbreed_model.predict(normalized_image_array)
        predicted_class_index = np.argmax(prediction)
        predicted_label = labels[predicted_class_index]
        confidence = float(prediction[0][predicted_class_index]) * 100

        return jsonify({
            'prediction': predicted_label,
            'confidence': f"{confidence:.2f}%"
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=False)
