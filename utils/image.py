import cv2
import numpy as np
from io import BytesIO
from PIL import Image

def load_image(file_or_path):
    if isinstance(file_or_path, bytes):
        img = np.frombuffer(file_or_path, np.uint8)
        img = cv2.imdecode(img, cv2.IMREAD_COLOR)
    elif isinstance(file_or_path, str):
        img = cv2.imread(file_or_path)
    else:
        raise ValueError("Invalid image input")
    if img is None:
        raise ValueError("Failed to load image")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # InsightFace expects RGB

    
def to_jsonable(obj):
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(x) for x in obj]
    return obj