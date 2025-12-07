import cv2
import numpy as np
from tensorflow.keras.applications import ResNet101
from tensorflow.keras.applications.resnet import preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras import layers


# -------------------------------------------------------------
# Prepare slice for ResNet
# -------------------------------------------------------------
def prepare_slice_for_resnet(slice_img):
    """Normalize CT slice and resize for ResNet."""

    img = slice_img - slice_img.min()
    if img.max() > 0:
        img = (img / img.max()) * 255
    img = img.astype(np.uint8)

    img = cv2.resize(img, (224, 224))

    img = np.stack([img, img, img], axis=-1)

    img = preprocess_input(img.astype(np.float32))

    return img


# -------------------------------------------------------------
# Transformer Encoder block
# -------------------------------------------------------------
def transformer_encoder(inputs, num_heads=4, ff_dim=512):
    x = layers.LayerNormalization(epsilon=1e-6)(inputs)

    attn = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=inputs.shape[-1]
    )(x, x)
    x = layers.Add()([inputs, attn])

    x_norm = layers.LayerNormalization(epsilon=1e-6)(x)

    ff = layers.Dense(ff_dim, activation="relu")(x_norm)
    ff = layers.Dense(inputs.shape[-1])(ff)

    return layers.Add()([x, ff])


# -------------------------------------------------------------
# MAIN FUNCTION: Extract Transformer-ResNet features
# -------------------------------------------------------------
def get_transformer_resnet_features(roi_ct,
                                    num_heads=4,
                                    ff_dim=512,
                                    num_layers=2):
    """
    Takes a 3D CT ROI volume and returns Transformer-enhanced
    ResNet-101 deep features as a 1D vector.
    """

    # ------------------------------
    # 1. Load ResNet (feature extractor)
    # ------------------------------
    resnet_model = ResNet101(
        include_top=False,
        weights='imagenet',
        pooling='avg'  # Output = (2048,)
    )

    # ------------------------------
    # 2. Extract slice-wise ResNet features
    # ------------------------------
    resnet_seq = []

    for z in range(roi_ct.shape[0]):
        slice_img = roi_ct[z]

        if np.max(slice_img) == np.min(slice_img):
            continue

        img = prepare_slice_for_resnet(slice_img)
        img = np.expand_dims(img, axis=0)

        feat = resnet_model.predict(img, verbose=0)[0]
        resnet_seq.append(feat)

    if len(resnet_seq) == 0:
        print("Warning: No valid slices for ResNet. Returning zeros.")
        return np.zeros(2048, dtype=np.float32)

    resnet_seq = np.array(resnet_seq)  # shape = (S, 2048)

    # ------------------------------
    # 3. Build Transformer model
    # ------------------------------
    inp = layers.Input(shape=(None, 2048))
    x = inp

    for _ in range(num_layers):
        x = transformer_encoder(x, num_heads=num_heads, ff_dim=ff_dim)

    x = layers.GlobalAveragePooling1D()(x)
    trans_model = Model(inp, x)

    # ------------------------------
    # 4. Transformer feature extraction
    # ------------------------------
    trans_feat = trans_model.predict(
        np.expand_dims(resnet_seq, axis=0),
        verbose=0
    )[0]

    return trans_feat.astype(np.float32)
