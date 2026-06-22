import os
import uuid
from flask import Flask, request, redirect, url_for, render_template
from ultralytics import YOLO
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "static", "results")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "gif"}

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["OUTPUT_FOLDER"] = OUTPUT_FOLDER
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(app.config["OUTPUT_FOLDER"], exist_ok=True)

model = YOLO(os.path.join(BASE_DIR, "best.pt"))


def allowed_file(filename):
    return "." in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def draw_detections(image, results):
    names = model.names
    if results.boxes is None or len(results.boxes) == 0:
        return image, []

    xyxy = results.boxes.xyxy
    cls_ids = results.boxes.cls
    confs = results.boxes.conf

    if hasattr(xyxy, 'cpu'):
        xyxy = xyxy.cpu().numpy()
    if hasattr(cls_ids, 'cpu'):
        cls_ids = cls_ids.cpu().numpy().astype(int)
    if hasattr(confs, 'cpu'):
        confs = confs.cpu().numpy()

    detections = []
    for box, cls_id, conf in zip(xyxy, cls_ids, confs):
        x1, y1, x2, y2 = map(int, box)
        label = names.get(int(cls_id), str(cls_id))
        color = (0, 0, 255) if label.lower() == "weed" else (0, 255, 0)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        text = f"{label}: {conf:.2f}"
        cv2.putText(image, text, (x1, max(y1 - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        detections.append({"label": label, "confidence": float(conf), "bbox": [x1, y1, x2, y2]})

    return image, detections


@app.route('/', methods=['GET', 'POST'])
def index():
    image_url = None
    message = None

    if request.method == 'POST':
        if 'image' not in request.files:
            message = 'No image file part in the request.'
            return render_template('index.html', message=message)

        file = request.files['image']
        if file.filename == '':
            message = 'No file selected.'
            return render_template('index.html', message=message)

        if file and allowed_file(file.filename):
            raw_data = file.read()
            image_array = np.frombuffer(raw_data, np.uint8)
            image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
            if image is None:
                message = 'Could not read the image. Please upload a valid image file.'
                return render_template('index.html', message=message)

            results = model(image)[0]
            annotated_image, detections = draw_detections(image, results)

            filename = f"{uuid.uuid4().hex}.jpg"
            output_path = os.path.join(app.config['OUTPUT_FOLDER'], filename)
            cv2.imwrite(output_path, annotated_image)
            image_url = url_for('static', filename=f'results/{filename}')

            if len(detections) == 0:
                message = 'No objects detected in the image.'
            else:
                weed_count = sum(1 for d in detections if d['label'].lower() == 'weed')
                message = f'Detected {len(detections)} object(s), including {weed_count} weed detection(s).'

        else:
            message = 'Allowed image formats: png, jpg, jpeg, bmp, gif.'

    return render_template('index.html', image_url=image_url, message=message)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
