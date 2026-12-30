
import cv2
import onnxruntime as ort
import numpy as np

# Load YOLO model
session = ort.InferenceSession("yolo11n.onnx")
input_name = session.get_inputs()[0].name

# COCO object names
classes = [
    "person", "bicycle", "car", "motorcycle", "airplane",
    "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
]

# Start webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

print("Object Detection Started!")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Cannot access webcam")
        break

    height, width = frame.shape[:2]

    # Prepare image for YOLO
    img = cv2.resize(frame, (640, 640))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.transpose(2, 0, 1)
    img = np.expand_dims(img, axis=0).astype(np.float32) / 255.0

    # Run object detection
    results = session.run(None, {input_name: img})
    predictions = results[0][0].T

    # Find highest confidence
    best_confidence = np.max(predictions[:, 4:])
    print("Maximum confidence:", round(float(best_confidence), 4))

    boxes = []
    confidences = []
    class_ids = []

    # Process predictions
    for detection in predictions:

        scores = detection[4:]
        class_id = int(np.argmax(scores))
        confidence = float(scores[class_id])

        if confidence > 0.25:

            x, y, w, h = detection[:4]

            x1 = int((x - w / 2) * width / 640)
            y1 = int((y - h / 2) * height / 640)
            box_width = int(w * width / 640)
            box_height = int(h * height / 640)

            boxes.append([x1, y1, box_width, box_height])
            confidences.append(confidence)
            class_ids.append(class_id)

    # Remove duplicate boxes
    indexes = cv2.dnn.NMSBoxes(
        boxes, confidences, 0.25, 0.45
    )

    if len(indexes) > 0:

        for i in np.array(indexes).flatten():

            x, y, w, h = boxes[i]
            class_id = class_ids[i]
            confidence = confidences[i]

            label = f"{classes[class_id]} {confidence:.2f}"

            cv2.rectangle(
                frame, (x, y), (x + w, y + h),
                (0, 255, 0), 2
            )

            cv2.putText(
                frame, label, (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 0), 2
            )

    cv2.imshow("YOLO Object Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
