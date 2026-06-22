import io
import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="Weed Detector", layout="centered")

@st.cache_resource
def load_model(path="best.pt"):
    return YOLO(path)

model = load_model()

st.title("Weed Detector — Streamlit")
st.write("Upload an image; the model will detect `weed` and `crop` and draw bounding boxes.")

uploaded_file = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg", "bmp", "gif"]) 

if uploaded_file is not None:
    file_bytes = np.frombuffer(uploaded_file.read(), np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image is None:
        st.error("Could not read the image. Please upload a valid image file.")
    else:
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="Input image", use_column_width=True)

        with st.spinner("Running detection..."):
            results = model(image)[0]

        names = model.names
        boxes = []
        if hasattr(results, 'boxes') and results.boxes is not None:
            xyxy = results.boxes.xyxy
            cls_ids = results.boxes.cls
            confs = results.boxes.conf

            if hasattr(xyxy, 'cpu'):
                xyxy = xyxy.cpu().numpy()
            if hasattr(cls_ids, 'cpu'):
                cls_ids = cls_ids.cpu().numpy().astype(int)
            if hasattr(confs, 'cpu'):
                confs = confs.cpu().numpy()

            for box, cls_id, conf in zip(xyxy, cls_ids, confs):
                x1, y1, x2, y2 = map(int, box)
                label = names.get(int(cls_id), str(cls_id))
                color = (0, 0, 255) if label.lower() == "weed" else (0, 255, 0)
                cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                text = f"{label}: {conf:.2f}"
                cv2.putText(image, text, (x1, max(y1 - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                boxes.append({"label": label, "confidence": float(conf), "bbox": [x1, y1, x2, y2]})

        st.subheader("Detections")
        if len(boxes) == 0:
            st.write("No objects detected.")
        else:
            st.write(boxes)

        # Prepare annotated image for display/download
        annotated_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        st.image(annotated_rgb, caption="Annotated image", use_column_width=True)

        # Provide download
        is_success, buffer = cv2.imencode('.jpg', image)
        if is_success:
            byte_io = io.BytesIO(buffer.tobytes())
            st.download_button(label="Download annotated image", data=byte_io, file_name="annotated.jpg", mime="image/jpeg")
