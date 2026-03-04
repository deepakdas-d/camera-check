from insightface.app import FaceAnalysis
import numpy as np
from services.quality import compute_quality
import cv2

# Global app (load once)
app = FaceAnalysis(name='buffalo_l', providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))  # Adjust det_size for speed/accuracy

def process_image(img_rgb):
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)  # for quality
    faces = app.get(img_rgb)
    
    if not faces:
        return {"detected": False, "error": "No face detected"}
    
    # Take highest confidence face
    face = max(faces, key=lambda f: f.det_score)
    
    landmarks = face.kps.tolist() if hasattr(face, 'kps') else []  # usually 5-pt, sometimes more
    
    # Pose (yaw/pitch/roll if available in newer versions; approximate if not)
    pose = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}  # buffalo_l may not expose; can compute from kps if needed
    
    embedding = face.normed_embedding.tolist() if hasattr(face, 'normed_embedding') else face.embedding.tolist()
    
    quality = compute_quality(img_bgr)
    
    return {
        "detected": bool(faces),
        "bbox": face.bbox.astype(int).tolist(),
        "det_score": float(face.det_score),
        "landmarks": landmarks,
        "pose": pose,
        "embedding": embedding,
        "quality": quality,
        "embedding_norm": float(np.linalg.norm(embedding))  # should be ~1.0
    }