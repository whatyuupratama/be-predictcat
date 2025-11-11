import tensorflow as tf
model = tf.keras.models.load_model('techmachine/catvnoncat_model.h5')
model.summary()