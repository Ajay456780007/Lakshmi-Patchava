import numpy as np
import pandas as pd
from keras import Sequential
from keras.layers import Conv1D, MaxPooling1D, Dense, Flatten, Input, GlobalMaxPooling1D
from keras.layers import Lambda
from keras import Model
from keras.optimizers import Adam
from Sub_Functions.Evaluate import main_est_parameters
# from proposed_model.transformer1 import PositionalEmbedding
# from proposed_model.transformer1 import Encoder
# from proposed_model.transformer1 import Decoder, MultiheadAttention
import tensorflow as tf
# from proposed_model.QCNN import QCNN, n_qubits
import tensorflow as tf
from tensorflow.keras import layers


class CBAMBLOCK(tf.keras.layers.Layer):
    def __init__(self, ratio=8):
        super(CBAMBLOCK, self).__init__()
        self.ratio = ratio

    def build(self, input_shape):
        channel = input_shape[-1]

        # channel attention
        self.shared_dense_one = Dense(channel // self.ratio, activation='relu')
        self.shared_dense_two = Dense(channel)

        # spatial attention
        self.conv1 = Conv1D(1, kernel_size=7, padding='same', activation='sigmoid')

    def call(self, x):
        # -------- Channel Attention --------
        avg_pool = tf.reduce_mean(x, axis=1, keepdims=True)
        max_pool = tf.reduce_max(x, axis=1, keepdims=True)

        avg_out = self.shared_dense_two(self.shared_dense_one(avg_pool))
        max_out = self.shared_dense_two(self.shared_dense_one(max_pool))

        channel_att = tf.nn.sigmoid(avg_out + max_out)
        x = x * channel_att

        # -------- Spatial Attention --------
        avg_pool_spatial = tf.reduce_mean(x, axis=-1, keepdims=True)
        max_pool_spatial = tf.reduce_max(x, axis=-1, keepdims=True)
        spatial = tf.concat([avg_pool_spatial, max_pool_spatial], axis=-1)

        spatial_att = self.conv1(spatial)
        x = x * spatial_att

        return x


import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input, Bidirectional, LSTM, Dense, Dropout, Layer, Concatenate
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import backend as K
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer


class AttentionLayer(Layer):
    def __init__(self, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(name='att_weight', shape=(input_shape[-1], input_shape[-1]),
                                 initializer='glorot_uniform', trainable=True)
        self.b = self.add_weight(name='att_bias', shape=(input_shape[-1],),
                                 initializer='zeros', trainable=True)
        self.u = self.add_weight(name='att_context', shape=(input_shape[-1],),
                                 initializer='glorot_uniform', trainable=True)
        super(AttentionLayer, self).build(input_shape)

    def call(self, x):
        # x shape: (batch_size, time_steps, features)
        uit = K.tanh(K.dot(x, self.W) + self.b)  # (batch_size, time_steps, features)
        ait = K.dot(uit, self.u)  # (batch_size, time_steps)
        a = K.exp(ait)

        # normalize to get weights
        a /= K.cast(K.sum(a, axis=1, keepdims=True) + K.epsilon(), K.floatx())
        a = K.expand_dims(a)
        weighted_input = x * a  # (batch_size, time_steps, features)
        output = K.sum(weighted_input, axis=1)  # (batch_size, features)
        return output

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[-1])


def proposed_model(x_train, x_test, y_train, y_test, Training_percentage, DB):
    # If training_percentage is used to remap train/test split, do it here.
    if Training_percentage < 1.0:
        x_train, x_val, y_train, y_val = train_test_split(
            x_train, y_train, test_size=1 - Training_percentage, random_state=42, stratify=y_train)
    else:
        x_val = x_test
        y_val = y_test

    num_classes = len(np.unique(y_train))
    # One-hot encoding of labels if needed
    lb = LabelBinarizer()
    y_train_enc = lb.fit_transform(y_train)
    y_val_enc = lb.transform(y_val)

    input_shape = x_train.shape[1:]  # (time_steps, features)
    inputs = Input(shape=input_shape)

    # First BiLSTM branch
    lstm1 = Bidirectional(LSTM(64, return_sequences=True))(inputs)
    attention1 = AttentionLayer()(lstm1)  # attention output shape (batch_size, features)

    # Second BiLSTM branch
    lstm2 = Bidirectional(LSTM(64, return_sequences=True))(inputs)
    attention2 = AttentionLayer()(lstm2)

    # Ensemble the two attentions
    merged = Concatenate()([attention1, attention2])
    x = Dropout(0.5)(merged)
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=inputs, outputs=outputs)
    model.compile(loss='categorical_crossentropy', optimizer=Adam(learning_rate=0.001), metrics=['accuracy'])

    history = model.fit(x_train, y_train_enc, validation_data=(x_val, y_val_enc),
                        epochs=30, batch_size=32, verbose=2)

    return model, history
