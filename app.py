import os
import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image


st.set_page_config(page_title="Real-Time Face Segmentation", page_icon="🎭", layout="wide")


IMG_SIZE = 256


# =========================
# FIND WEIGHTS AUTOMATICALLY
# =========================
def get_weights_path():
    possible_paths = [
        "unetmobilenetv2best.weights.h5",
        "unet_mobilenetv2_best.weights.h5",
        os.path.join("savedmodels", "unetmobilenetv2best.weights.h5"),
        os.path.join("savedmodels", "unet_mobilenetv2_best.weights.h5"),
        "/content/drive/MyDrive/Real-Time Face Segmentation for Movie Cast/savedmodels/unetmobilenetv2best.weights.h5",
        "/content/drive/MyDrive/Real-Time Face Segmentation for Movie Cast/savedmodels/unet_mobilenetv2_best.weights.h5",
    ]

    for path in possible_paths:
        if os.path.exists(path):
            return path
    return None


def upsample(filters, size, apply_dropout=False):
    initializer = tf.random_normal_initializer(0.0, 0.02)
    result = tf.keras.Sequential()
    result.add(
        tf.keras.layers.Conv2DTranspose(
            filters,
            size,
            strides=2,
            padding="same",
            kernel_initializer=initializer,
            use_bias=False,
        )
    )
    result.add(tf.keras.layers.BatchNormalization())
    if apply_dropout:
        result.add(tf.keras.layers.Dropout(0.3))
    result.add(tf.keras.layers.ReLU())
    return result


def build_unet_mobilenetv2(input_shape=(256, 256, 3)):
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet"
    )

    layer_names = [
        "block_1_expand_relu",
        "block_3_expand_relu",
        "block_6_expand_relu",
        "block_13_expand_relu",
        "block_16_project"
    ]

    base_model_outputs = [base_model.get_layer(name).output for name in layer_names]
    down_stack = tf.keras.Model(inputs=base_model.input, outputs=base_model_outputs)
    down_stack.trainable = False

    up_stack = [
        upsample(512, 3, apply_dropout=True),
        upsample(256, 3, apply_dropout=True),
        upsample(128, 3),
        upsample(64, 3),
    ]

    inputs = tf.keras.layers.Input(shape=input_shape)
    skips = down_stack(inputs)
    x = skips[-1]
    skips = reversed(skips[:-1])

    for up, skip in zip(up_stack, skips):
        x = up(x)
        x = tf.keras.layers.Concatenate()([x, skip])

    last = tf.keras.layers.Conv2DTranspose(
        1, 3, strides=2, padding="same", activation="sigmoid"
    )

    outputs = last(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    return model


@st.cache_resource
def load_segmentation_model():
    weights_path = get_weights_path()
    if weights_path is None:
        raise FileNotFoundError(
            "Weights file not found. Please place the file in app folder or savedmodels folder."
        )

    model = build_unet_mobilenetv2(input_shape=(IMG_SIZE, IMG_SIZE, 3))
    model.load_weights(weights_path)
    return model, weights_path


def preprocess_image(uploaded_file):
    image = Image.open(uploaded_file).convert("RGB")
    original = np.array(image)
    resized = cv2.resize(original, (IMG_SIZE, IMG_SIZE))
    input_image = resized.astype(np.float32)
    input_image = tf.keras.applications.mobilenet_v2.preprocess_input(input_image)
    input_image = np.expand_dims(input_image, axis=0)
    return original, resized, input_image


def predict_mask(model, input_image, threshold=0.5):
    pred = model.predict(input_image, verbose=0)[0]
    pred_mask = pred.squeeze()
    binary_mask = (pred_mask > threshold).astype(np.uint8) * 255
    return pred_mask, binary_mask


def resize_mask_to_original(mask, original_shape):
    h, w = original_shape[:2]
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)


# ======== NEW: create bounding boxes from mask ========
def create_box_image(original_image, mask):
    """
    mask: binary mask (0 / 255) same size as original_image
    """
    h, w = original_image.shape[:2]

    # thoda clean mask
    kernel = np.ones((3, 3), np.uint8)
    mask_clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask_clean = cv2.dilate(mask_clean, kernel, iterations=1)

    contours, _ = cv2.findContours(mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxed = original_image.copy()

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 100:   # noise hatao
            continue
        x, y, w_box, h_box = cv2.boundingRect(cnt)
        cv2.rectangle(boxed, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)

    return boxed
# ======================================================


# =========================
# SIDEBAR
# =========================
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "",
    ["Introduction", "How it Works", "Prediction", "About"]
)


# =========================
# INTRODUCTION PAGE
# =========================
if page == "Introduction":
    st.header("🎭 Real-Time Face Segmentation")
    st.markdown(
        '<div class="sub-text">This application segments the face region from an uploaded image and generates a binary mask and an overlay result using a U-Net model with a MobileNetV2 encoder.</div>',
        unsafe_allow_html=True
    )

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="small-title">Project Overview</div>', unsafe_allow_html=True)
    st.write(
        "This project focuses on face segmentation, where the goal is to identify the facial region at the pixel level. "
        "Unlike simple image classification, segmentation predicts a mask that marks the exact area of interest in the image. "
        "The model used here combines the U-Net decoder with a pretrained MobileNetV2 encoder for efficient and accurate prediction."
    )
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="small-title">What this app does</div>', unsafe_allow_html=True)
    st.write(
        "- Accepts an image upload\n"
        "- Preprocesses the image to match model input format\n"
        "- Predicts a face segmentation mask\n"
        "- Displays the original image, binary mask, and bounding-box result"
    )
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="highlight-box">', unsafe_allow_html=True)
    st.write(
        "**Model note:** The app loads a weights-only checkpoint, so the exact same U-Net + MobileNetV2 architecture is recreated before loading the saved weights."
    )
    st.markdown('</div>', unsafe_allow_html=True)


# =========================
# HOW IT WORKS PAGE
# =========================
elif page == "How it Works":
    st.title("⚙️ How it Works")

    st.markdown("""
    This project performs **face segmentation**, where the model predicts the face region at pixel level.
    The input image is resized to **256x256**, passed through the trained **U-Net + MobileNetV2** model,
    and the output is a predicted mask that highlights the facial area.
    """)

    st.subheader("Pipeline")
    st.write("""
    1. User uploads an image  
    2. Image is resized to 256x256  
    3. MobileNetV2 preprocessing is applied  
    4. Image goes into encoder layers  
    5. Decoder reconstructs segmentation mask  
    6. Threshold is applied to create binary mask  
    7. Mask is resized back to original image size  
    8. Bounding box is drawn on original image  
    """)

    st.subheader("Architecture Flow")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(
            """
            <div style="
                background-color:#e3f2fd;
                padding:20px;
                border-radius:12px;
                text-align:center;
                font-weight:bold;
                color:#0d47a1;
                min-height:120px;
                display:flex;
                align-items:center;
                justify-content:center;
            ">
                Input Image<br>(256 x 256 x 3)
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            """
            <div style="
                background-color:#ede7f6;
                padding:20px;
                border-radius:12px;
                text-align:center;
                font-weight:bold;
                color:#4a148c;
                min-height:120px;
                display:flex;
                align-items:center;
                justify-content:center;
            ">
                Encoder<br>MobileNetV2
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            """
            <div style="
                background-color:#e8f5e9;
                padding:20px;
                border-radius:12px;
                text-align:center;
                font-weight:bold;
                color:#1b5e20;
                min-height:120px;
                display:flex;
                align-items:center;
                justify-content:center;
            ">
                Decoder<br>U-Net Upsampling
            </div>
            """,
            unsafe_allow_html=True
        )

    with col4:
        st.markdown(
            """
            <div style="
                background-color:#fff3e0;
                padding:20px;
                border-radius:12px;
                text-align:center;
                font-weight:bold;
                color:#e65100;
                min-height:120px;
                display:flex;
                align-items:center;
                justify-content:center;
            ">
                Output Mask<br>(256 x 256 x 1)
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(
        """
        <div style="
            background-color:#f5f5f5;
            padding:18px;
            border-radius:12px;
            border-left:5px solid #616161;
        ">
            <b>Simple Explanation:</b><br><br>
            - <b>Input Image:</b> Original face image is given to the model.<br>
            - <b>Encoder:</b> MobileNetV2 extracts important visual features from the image.<br>
            - <b>Decoder:</b> U-Net upsamples those features to rebuild the face region pixel by pixel.<br>
            - <b>Output Mask:</b> Final segmentation mask highlights the predicted facial area.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.subheader("Why U-Net + MobileNetV2?")
    st.write("""
    - **MobileNetV2** is lightweight and good at extracting image features  
    - **U-Net** is powerful for segmentation because it restores spatial details  
    - Together, they provide a good balance of speed and segmentation quality  
    """)


# =========================
# PREDICTION PAGE
# =========================
elif page == "Prediction":
    st.title("🖼️ Prediction")

    uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])
    threshold = st.slider("Mask Threshold", 0.1, 0.9, 0.5, 0.05)

    if uploaded_file is not None:
        try:
            with st.spinner("Loading model and generating prediction..."):
                model, used_weights_path = load_segmentation_model()
                original_img, resized_img, input_img = preprocess_image(uploaded_file)
                pred_mask, binary_mask = predict_mask(model, input_img, threshold=threshold)
                binary_mask_original = resize_mask_to_original(binary_mask, original_img.shape)
                boxed_img = create_box_image(original_img, binary_mask_original)

            st.success(f"Prediction completed. Loaded weights from: {used_weights_path}")

            c1, c2, c3 = st.columns(3)
            with c1:
                st.image(original_img, caption="Original Image", use_container_width=True)
            with c2:
                st.image(binary_mask_original, caption="Predicted Mask", use_container_width=True)
            with c3:
                st.image(boxed_img, caption="Bounding Box Result", use_container_width=True)

        except Exception as e:
            st.error(f"Error while loading model or generating prediction: {e}")


# =========================
# ABOUT PAGE
# =========================
elif page == "About":
    st.markdown('<div class="main-title">ℹ️ About</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="small-title">Project Description</div>', unsafe_allow_html=True)
    st.write(
        "This application was developed as a deep learning project for face segmentation. "
        "Its purpose is to demonstrate how a convolutional neural network can identify the face region in an image and represent it as a segmentation mask."
    )
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="small-title">Technical Details</div>', unsafe_allow_html=True)
    st.write(
        "- Model: U-Net with MobileNetV2 encoder\n"
        "- Input size: 256 x 256 x 3\n"
        "- Output: 256 x 256 x 1 binary face mask\n"
        "- Framework: TensorFlow / Keras\n"
        "- App framework: Streamlit"
    )
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="small-title">Purpose</div>', unsafe_allow_html=True)
    st.write(
        "The goal of this project is to show the complete deployment flow of a segmentation model, "
        "from preprocessing and model loading to prediction and visualization in a simple user interface."
    )
    st.markdown('</div>', unsafe_allow_html=True)


st.markdown("<br><div class='footer-note'>Built for face segmentation using deep learning.</div>", unsafe_allow_html=True)