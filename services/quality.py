import cv2
import numpy as np

def compute_quality(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # Blur (Laplacian variance - higher = sharper)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    
    # Noise (simple high-freq std dev approximation)
    high_freq = cv2.Laplacian(gray, cv2.CV_64F)
    noise = np.std(high_freq)
    
    # Brightness & Contrast
    mean_brightness = np.mean(gray)
    contrast = gray.std()
    
    # Simple composite quality score (0-1 heuristic)
    blur_score = min(lap_var / 500.0, 1.0)   # tune divisor based on tests
    noise_score = max(0, 1 - noise / 30.0)
    bright_score = min(max((mean_brightness - 50) / 150.0, 0), 1)
    
    quality_score = (blur_score + noise_score + bright_score) / 3
    
    return {
        "blur": round(lap_var, 2),
        "noise": round(noise, 2),
        "brightness": round(mean_brightness, 1),
        "contrast": round(contrast, 1),
        "score": round(quality_score, 3)
    }