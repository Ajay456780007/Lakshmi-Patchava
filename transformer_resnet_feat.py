import tensorflow as tf
from tensorflow.keras.applications import ResNet101
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense, LayerNormalization, MultiHeadAttention,
    Dropout, GlobalMaxPooling1D, Reshape
)
import numpy as np
import cv2


base_model = ResNet101(
    include_top=False,
    weights="imagenet",
    input_shape=(224, 224, 3)
)

resnet_feat_model = Model(
    inputs=base_model.input,
    outputs=base_model.layers[-1].output   # shape (7,7,2048)
)

resnet_feat_model.trainable = False


def transformer_encoder(x, num_heads=4, key_dim=64, ff_dim=256, dropout=0.1):

    attn = MultiHeadAttention(num_heads=num_heads, key_dim=key_dim)(x, x)
    attn = Dropout(dropout)(attn)
    x = LayerNormalization()(x + attn)

    ffn = Dense(ff_dim, activation="relu")(x)
    ffn = Dense(x.shape[-1])(ffn)
    ffn = Dropout(dropout)(ffn)

    features = GlobalMaxPooling1D()(ffn)

    return features


def get_transformer_resnet_features_volume(ct_volume):
    """
    ct_volume : numpy array (Slices, H, W)

    Returns:
        1D feature vector (2048,)
    """

    slice_features = []
    num_slices = ct_volume.shape[0]

    for z in range(num_slices):
        slice_img = ct_volume[z]

        # Resize & convert to 3-channel
        slice_img = cv2.resize(slice_img, (224, 224))
        slice_img = np.stack([slice_img] * 3, axis=-1)

        # Add batch dimension
        slice_img = np.expand_dims(slice_img, axis=0).astype(np.float32)

        # ResNet feature map → (1,7,7,2048)
        resnet_out = resnet_feat_model.predict(slice_img, verbose=0)

        # Tokens → (1,49,2048)
        tokens = Reshape((49, 2048))(resnet_out)

        # Transformer output → (1,2048)
        feat = transformer_encoder(tokens).numpy().squeeze()

        slice_features.append(feat)

    # Safety
    if len(slice_features) == 0:
        return np.zeros(2048, dtype=np.float32)

    # Mean pooling across slices
    volume_features = np.mean(slice_features, axis=0).astype(np.float32)

    return volume_features
