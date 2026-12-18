from pathlib import Path
import os

ROOT = Path(__file__).parent
WEIGHTS = Path(os.getenv("ROAD_MODEL_PATH", ROOT / "models" / "best.pt"))

def model_status():
    if not WEIGHTS.exists():
        return f"No model weights found at {WEIGHTS}. Manual inspection mode is available."
    try:
        import ultralytics
        return f"YOLO weights found: {WEIGHTS}"
    except ImportError:
        return "Weights found, but ultralytics is not installed. Install requirements."

def detect_image(image_path):
    if not WEIGHTS.exists():
        return {"available":False,"message":f"No trained model found at {WEIGHTS}. Follow TRAINING_GUIDE.md to add your model."}
    try:
        from ultralytics import YOLO
        from PIL import Image
        model = YOLO(str(WEIGHTS))
        results = model(image_path)
        plotted = results[0].plot()
        from PIL import Image
        output = Image.fromarray(plotted[..., ::-1])
        detections = []
        for box in results[0].boxes:
            cls = int(box.cls[0])
            detections.append({"class": model.names.get(cls, str(cls)), "confidence": round(float(box.conf[0]), 3)})
        return {"available":True,"image":output,"count":len(detections),"detections":detections}
    except Exception as exc:
        return {"available":False,"message":f"Model inference failed: {exc}"}
