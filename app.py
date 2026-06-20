import os
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image
from ultralytics import YOLO
from tensorflow.keras.models import load_model


# =========================================================
# Page Setting
# =========================================================
st.set_page_config(
    page_title="Face Expression Recognition System",
    page_icon="🙂",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# Custom CSS for Better UI
# =========================================================
st.markdown(
    """
    <style>
    .main-title {
        font-size: 38px;
        font-weight: 800;
        color: #1f4e79;
        margin-bottom: 5px;
    }

    .sub-title {
        font-size: 18px;
        color: #555555;
        margin-bottom: 25px;
    }

    .metric-card {
        background-color: #f7f9fc;
        padding: 18px;
        border-radius: 15px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        text-align: center;
        border: 1px solid #e6eaf0;
    }

    .metric-card h3 {
        margin: 0;
        color: #1f4e79;
        font-size: 28px;
    }

    .metric-card p {
        margin: 5px 0 0 0;
        color: #555555;
        font-size: 15px;
    }

    .info-box {
        background-color: #ffffff;
        padding: 18px;
        border-radius: 14px;
        border: 1px solid #e6eaf0;
        margin-bottom: 15px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# Header
# =========================================================
st.markdown(
    '<div class="main-title">Intelligent Face Detection and Expression Recognition System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">YOLOv8 Face Detection + FER2013 CNN Emotion Recognition + Sentiment Analysis</div>',
    unsafe_allow_html=True
)


# =========================================================
# Emotion Labels
# Must match LabelEncoder order from training:
# ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
# =========================================================
EMOTION_LABELS = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]


# =========================================================
# Sidebar Settings
# =========================================================
st.sidebar.title("⚙️ Settings")

confidence_threshold = st.sidebar.slider(
    "Face detection confidence threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.25,
    step=0.05
)

image_size = st.sidebar.selectbox(
    "YOLO image size",
    options=[320, 416, 512, 640, 800],
    index=3
)

show_cropped_faces = st.sidebar.checkbox(
    "Show cropped detected faces",
    value=True
)

show_probability_tables = st.sidebar.checkbox(
    "Show emotion probability tables",
    value=True
)

show_detection_metrics = st.sidebar.checkbox(
    "Show face detection metrics table",
    value=True
)

st.sidebar.markdown("---")
st.sidebar.info(
    "Upload an image. The system will detect faces, recognize expressions, "
    "analyze sentiment, and display tables, charts, and visual results."
)


# =========================================================
# Sentiment Analysis Function
# =========================================================
def get_sentiment(emotion):
    if emotion in ["happy", "surprise"]:
        sentiment = "Positive"
        text = "The detected facial expression suggests a positive emotional state."

    elif emotion in ["angry", "disgust", "fear", "sad"]:
        sentiment = "Negative"
        text = "The detected facial expression suggests a negative emotional state."

    elif emotion == "neutral":
        sentiment = "Neutral"
        text = "The detected facial expression suggests a neutral emotional state."

    else:
        sentiment = "Unknown"
        text = "Sentiment could not be determined."

    return sentiment, text


# =========================================================
# Load Emotion Recognition Model
# =========================================================
@st.cache_resource
def load_emotion_model_cached():
    model = load_model("FER2013/models/best_fer2013_model.keras")
    return model


# =========================================================
# Load YOLOv8 Face Detection Model
# =========================================================
@st.cache_resource
def load_face_model_cached():
    model = YOLO("YOLO_Training_Result/best.pt")
    return model


# =========================================================
# Load Face Detection Metrics
# =========================================================
@st.cache_data
def load_face_detection_metrics():
    metrics_file = "YOLO_Training_Result/face_detection_metrics.csv"

    if os.path.exists(metrics_file):
        return pd.read_csv(metrics_file)

    return pd.DataFrame({
        "Metric": [
            "Precision",
            "Recall",
            "mAP@0.5",
            "mAP@0.5:0.95",
            "Model",
            "Dataset",
            "Epochs"
        ],
        "Value": [
            "Not evaluated yet",
            "Not evaluated yet",
            "Not evaluated yet",
            "Not evaluated yet",
            "YOLOv8n-face",
            "Custom / pretrained model",
            "100"
        ]
    })


# =========================================================
# Load Models
# =========================================================
with st.spinner("Loading YOLOv8 face detection model and emotion recognition model..."):
    emotion_model = load_emotion_model_cached()
    face_model = load_face_model_cached()


# =========================================================
# Emotion Prediction Function
# =========================================================
def predict_emotion(face_crop_bgr):
    # Convert detected face to grayscale
    gray = cv2.cvtColor(face_crop_bgr, cv2.COLOR_BGR2GRAY)

    # Resize to FER2013 input size
    resized = cv2.resize(gray, (48, 48))

    # Normalize image
    normalized = resized / 255.0

    # Reshape for CNN model: (1, 48, 48, 1)
    input_img = normalized.reshape(1, 48, 48, 1).astype("float32")

    # Predict emotion
    prediction = emotion_model.predict(input_img, verbose=0)[0]

    pred_index = int(np.argmax(prediction))
    emotion = EMOTION_LABELS[pred_index]
    confidence = float(prediction[pred_index]) * 100

    # All class confidence scores
    all_scores = {}
    for i, label in enumerate(EMOTION_LABELS):
        all_scores[label] = round(float(prediction[i]) * 100, 2)

    return emotion, confidence, all_scores, resized


# =========================================================
# Pie Chart Function
# =========================================================
def draw_pie_chart(series, title):
    fig, ax = plt.subplots(figsize=(5, 5))

    ax.pie(
        series.values,
        labels=series.index,
        autopct="%1.1f%%",
        startangle=90
    )

    ax.set_title(title)
    ax.axis("equal")

    st.pyplot(fig)
    plt.close(fig)


# =========================================================
# Bar Chart Function
# =========================================================
def draw_confidence_bar_chart(score_df):
    chart_df = score_df.set_index("Emotion")
    st.bar_chart(chart_df)


# =========================================================
# Image Upload Section
# =========================================================
st.markdown("### 📤 Upload Image")

uploaded_file = st.file_uploader(
    "Upload a clear face image or group photo",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is None:
    st.info("Please upload an image to start face detection and emotion recognition.")
    st.stop()


# =========================================================
# Read Uploaded Image
# =========================================================
image = Image.open(uploaded_file).convert("RGB")
image_rgb = np.array(image)

# Convert RGB to BGR for OpenCV and YOLO
image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

left_col, right_col = st.columns([1, 1])

with left_col:
    st.subheader("1. Uploaded Image")
    st.image(image_rgb, use_container_width=True)

with right_col:
    st.subheader("Image Information")
    st.write(f"**File name:** {uploaded_file.name}")
    st.write(f"**Image size:** {image_rgb.shape[1]} × {image_rgb.shape[0]}")
    st.write(f"**Detection threshold:** {confidence_threshold}")
    st.write(f"**YOLO image size:** {image_size}")


# =========================================================
# YOLOv8 Face Detection
# =========================================================
with st.spinner("Detecting faces and predicting facial expressions..."):
    results = face_model(
        image_bgr,
        conf=confidence_threshold,
        imgsz=image_size,
        verbose=False
    )


output_image = image_bgr.copy()
result_table = []
cropped_faces = []
face_number = 0

height, width, _ = image_bgr.shape


# =========================================================
# Process Detection Results
# =========================================================
for result in results:
    boxes = result.boxes

    for box in boxes:
        # Bounding box coordinates
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        face_confidence = float(box.conf[0]) * 100

        # Keep coordinates inside image
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(width, x2)
        y2 = min(height, y2)

        # Ignore invalid boxes
        if x2 <= x1 or y2 <= y1:
            continue

        # Crop detected face
        face_crop = image_bgr[y1:y2, x1:x2]

        if face_crop.size == 0:
            continue

        face_number += 1

        # Emotion prediction
        emotion, emotion_confidence, all_scores, cropped_gray = predict_emotion(face_crop)

        # Sentiment analysis
        sentiment, sentiment_text = get_sentiment(emotion)

        # Text for bounding box
        label_text = f"Face {face_number}: {emotion} {emotion_confidence:.1f}% | {sentiment}"

        # Draw bounding box
        cv2.rectangle(
            output_image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3
        )

        cv2.putText(
            output_image,
            label_text,
            (x1, max(30, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 0),
            2
        )

        # Add result to table
        result_table.append({
            "Face No.": face_number,
            "Face Detection Confidence (%)": round(face_confidence, 2),
            "Predicted Emotion": emotion,
            "Emotion Confidence (%)": round(emotion_confidence, 2),
            "Sentiment": sentiment,
            "Sentiment Analysis": sentiment_text,
            "Bounding Box": f"x1={x1}, y1={y1}, x2={x2}, y2={y2}"
        })

        # Store cropped face info
        cropped_faces.append({
            "face_no": face_number,
            "crop_gray": cropped_gray,
            "crop_bgr": face_crop,
            "emotion": emotion,
            "emotion_confidence": emotion_confidence,
            "sentiment": sentiment,
            "scores": all_scores
        })


# =========================================================
# Display Detection Output
# =========================================================
st.subheader("2. Face Detection Result with Bounding Boxes")

output_rgb = cv2.cvtColor(output_image, cv2.COLOR_BGR2RGB)
st.image(output_rgb, use_container_width=True)


if len(result_table) == 0:
    st.warning("No face detected. Try another clear image or reduce the confidence threshold from the sidebar.")
    st.stop()


# =========================================================
# Summary Cards
# =========================================================
result_df = pd.DataFrame(result_table)

total_faces = len(result_df)
avg_face_conf = round(result_df["Face Detection Confidence (%)"].mean(), 2)
top_emotion = result_df["Predicted Emotion"].value_counts().idxmax()
top_sentiment = result_df["Sentiment"].value_counts().idxmax()

card1, card2, card3, card4 = st.columns(4)

with card1:
    st.markdown(
        f"""
        <div class="metric-card">
            <h3>{total_faces}</h3>
            <p>Total Faces Detected</p>
        </div>
        """,
        unsafe_allow_html=True
    )

with card2:
    st.markdown(
        f"""
        <div class="metric-card">
            <h3>{avg_face_conf}%</h3>
            <p>Average Detection Confidence</p>
        </div>
        """,
        unsafe_allow_html=True
    )

with card3:
    st.markdown(
        f"""
        <div class="metric-card">
            <h3>{top_emotion}</h3>
            <p>Most Common Emotion</p>
        </div>
        """,
        unsafe_allow_html=True
    )

with card4:
    st.markdown(
        f"""
        <div class="metric-card">
            <h3>{top_sentiment}</h3>
            <p>Overall Sentiment</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# Tabs for Better UI
# =========================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Result Table",
    "🥧 Charts",
    "🙂 Cropped Faces",
    "📈 Probability",
    "📋 Model Metrics"
])


# =========================================================
# Tab 1: Result Table
# =========================================================
with tab1:
    st.subheader("3. Emotion Prediction and Sentiment Result Table")
    st.dataframe(result_df, use_container_width=True)

    csv_data = result_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Result Table as CSV",
        data=csv_data,
        file_name="face_expression_results.csv",
        mime="text/csv"
    )


# =========================================================
# Tab 2: Pie Charts
# =========================================================
with tab2:
    st.subheader("4. Emotion and Sentiment Pie Charts")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        emotion_counts = result_df["Predicted Emotion"].value_counts()
        draw_pie_chart(emotion_counts, "Emotion Distribution")

    with chart_col2:
        sentiment_counts = result_df["Sentiment"].value_counts()
        draw_pie_chart(sentiment_counts, "Sentiment Distribution")

    st.markdown("### Face Detection Confidence")

    confidence_chart_df = result_df[
        ["Face No.", "Face Detection Confidence (%)"]
    ].set_index("Face No.")

    st.bar_chart(confidence_chart_df)


# =========================================================
# Tab 3: Cropped Faces
# =========================================================
with tab3:
    st.subheader("5. Cropped Detected Faces")

    if show_cropped_faces:
        columns = st.columns(min(4, len(cropped_faces)))

        for idx, face in enumerate(cropped_faces):
            with columns[idx % len(columns)]:
                st.image(
                    face["crop_gray"],
                    caption=(
                        f"Face {face['face_no']} | "
                        f"{face['emotion']} ({face['emotion_confidence']:.1f}%) | "
                        f"{face['sentiment']}"
                    ),
                    width=170
                )
    else:
        st.info("Cropped faces are hidden. Enable them from the sidebar.")


# =========================================================
# Tab 4: Probability Tables and Pie Charts Per Face
# =========================================================
with tab4:
    st.subheader("6. Emotion Probability Details")

    if show_probability_tables:
        for face in cropped_faces:
            with st.expander(
                f"Face {face['face_no']} - {face['emotion']} ({face['emotion_confidence']:.2f}%)",
                expanded=False
            ):
                score_df = pd.DataFrame({
                    "Emotion": list(face["scores"].keys()),
                    "Confidence (%)": list(face["scores"].values())
                })

                prob_col1, prob_col2 = st.columns([1, 1])

                with prob_col1:
                    st.dataframe(score_df, use_container_width=True)

                with prob_col2:
                    face_series = score_df.set_index("Emotion")["Confidence (%)"]
                    draw_pie_chart(
                        face_series,
                        f"Face {face['face_no']} Emotion Probability"
                    )

                st.markdown("#### Emotion Confidence Bar Chart")
                draw_confidence_bar_chart(score_df)
    else:
        st.info("Probability tables are hidden. Enable them from the sidebar.")


# =========================================================
# Tab 5: Model Metrics
# =========================================================
with tab5:
    st.subheader("7. Face Detection Accuracy Metrics")

    if show_detection_metrics:
        face_metrics_df = load_face_detection_metrics()
        st.dataframe(face_metrics_df, use_container_width=True)

        st.caption(
            "If values show 'Not evaluated yet', check that "
            "YOLO_Training_Result/face_detection_metrics.csv exists."
        )
    else:
        st.info("Face detection metrics table is hidden. Enable it from the sidebar.")

    st.subheader("Current Uploaded Image Detection Summary")

    summary_df = pd.DataFrame({
        "Metric": [
            "Total Faces Detected",
            "Average Face Detection Confidence (%)",
            "Most Common Emotion",
            "Overall Sentiment"
        ],
        "Value": [
            total_faces,
            avg_face_conf,
            top_emotion,
            top_sentiment
        ]
    })

    st.dataframe(summary_df, use_container_width=True)


# =========================================================
# Footer
# =========================================================
st.markdown("---")
st.success("Analysis completed successfully.")