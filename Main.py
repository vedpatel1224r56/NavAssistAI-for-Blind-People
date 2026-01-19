import cv2
import torch
import numpy as np
import pyttsx3
from queue import Queue, Empty
from torchvision import transforms, models
from ultralytics import YOLO  # For object detection

# Load the pre-trained DeepLabV3 model with MobileNetV3 backbone
def load_deeplabv3_model():
    model = models.segmentation.deeplabv3_mobilenet_v3_large(
        weights=models.segmentation.DeepLabV3_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1
    )
    model.eval()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    print(f"Using device: {device}")
    return model, device

# Load YOLOv8 model for object detection
def load_yolo_model():
    return YOLO("yolov8n.pt")  # Using YOLOv8 nano for real-time performance

# Preprocess the image
def preprocess_image(image, target_size=(224, 224)):
    if image is None:
        raise ValueError("Received an empty image for processing")
    image_resized = cv2.resize(image, target_size)
    image_rgb = cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return transform(image_rgb).unsqueeze(0)

# Predict segmentation map
def predict_segmentation(model, image_tensor, device):
    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        output = model(image_tensor)['out'][0]
        return torch.argmax(output, dim=0)

# Extract object counts and bounding boxes
def extract_objects_from_mask(mask):
    mask_array = mask.cpu().numpy()
    class_labels = {15: "Person", 56: "Chair", 17: "Door"}  # Added chair and door class IDs
    class_counts = {label: (mask_array == class_id).sum() for class_id, label in class_labels.items()}
    bounding_boxes = {}

    for class_id, label in class_labels.items():
        coords = np.column_stack(np.where(mask_array == class_id))
        if len(coords) > 0:
            y1, x1 = coords.min(axis=0)
            y2, x2 = coords.max(axis=0)
            bounding_boxes[label] = (x1, y1, x2, y2)

    return class_counts, bounding_boxes

# Object detection using YOLO
def detect_objects_yolo(model, frame):
    results = model(frame)
    detected_objects = []
    for result in results:
        for box in result.boxes:
            class_id = int(box.cls)
            confidence = box.conf[0].item()
            if confidence > 0.5:  # Set threshold
                label = model.names[class_id]
                detected_objects.append((label, box.xyxy[0]))  # Returning label and coordinates
    return detected_objects

# Nordic-style vertical step estimation
def estimate_steps_nordic(bounding_boxes, previous_positions, vertical_threshold=15):
    steps = 0
    for label, (x1, y1, x2, y2) in bounding_boxes.items():
        if label == "Person":
            current_centroid_y = (y1 + y2) / 2
            if label in previous_positions:
                prev_centroid_y = previous_positions[label]
                delta_y = abs(current_centroid_y - prev_centroid_y)
                if delta_y > vertical_threshold:
                    steps += 1
            previous_positions[label] = current_centroid_y
    return steps, previous_positions

# Visualize mask
def visualize_mask(original_image, mask, bounding_boxes):
    mask = mask.cpu().numpy()
    mask_resized = cv2.resize(mask.astype(np.uint8), (original_image.shape[1], original_image.shape[0]),
                              interpolation=cv2.INTER_NEAREST)
    mask_overlay = np.zeros_like(original_image)
    mask_overlay[mask_resized > 0] = (0, 255, 0)
    overlayed_frame = cv2.addWeighted(original_image, 0.5, mask_overlay, 0.5, 0)

    for label, (x1, y1, x2, y2) in bounding_boxes.items():
        cv2.rectangle(overlayed_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(overlayed_frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    return overlayed_frame

# Main script
if __name__ == "__main__":
    model, device = load_deeplabv3_model()
    yolo_model = load_yolo_model()

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 15)

    audio_queue = Queue()
    engine = pyttsx3.init()
    previous_positions = {}
    frame_count = 0
    total_steps = 0
    person_detected = False

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("Failed to capture frame")
                break

            frame_count += 1
            if frame_count % 3 != 0:
                continue

            try:
                image_tensor = preprocess_image(frame)
                mask = predict_segmentation(model, image_tensor, device)
                object_counts, bounding_boxes = extract_objects_from_mask(mask)

                person_detected_now = "Person" in object_counts and object_counts["Person"] > 0
                steps, previous_positions = estimate_steps_nordic(bounding_boxes, previous_positions)
                total_steps += steps

                detected_objects = detect_objects_yolo(yolo_model, frame)

                if person_detected_now != person_detected:
                    person_detected = person_detected_now
                    if person_detected:
                        audio_queue.put("Person detected AHEAD. Please start walking SLOWLY.")
                    else:
                        audio_queue.put("Person not detected.Keep walking ahead.")

                for obj, bbox in detected_objects:
                    x1, y1, x2, y2 = bbox
                    # Logic for chair detection and audio feedback
                    if obj == "chair":
                        if x1 < frame.shape[1] // 2:
                            audio_queue.put("Move RIGHT, chair detected on the left.Slowly start walking")
                        else:
                            audio_queue.put("Move LEFT, chair detected on the right.Slowly start walking")
                    # Logic for door detection and audio feedback
                    elif obj == "door":
                        audio_queue.put("Door ahead, please approach it.")

                overlayed_frame = visualize_mask(frame, mask, bounding_boxes)
                cv2.putText(overlayed_frame, f"Total Steps: {total_steps}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (255, 255, 0), 2)

                while not audio_queue.empty():
                    try:
                        engine.say(audio_queue.get_nowait())
                        engine.runAndWait()
                    except Empty:
                        pass

                cv2.imshow('Segmentation Overlay', overlayed_frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            except Exception as e:
                print(f"Error during frame processing: {e}")

    finally:
        cap.release()
        cv2.destroyAllWindows()