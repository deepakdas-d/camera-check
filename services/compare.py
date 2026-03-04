import numpy as np

def compare_embeddings(emb_a, emb_b, threshold=0.55):
    a = np.array(emb_a)
    b = np.array(emb_b)
    sim = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    
    # ← Fix: force to Python bool
    match = bool(sim >= threshold)   # or match = (sim >= threshold).item()
    
    return {
        "similarity": round(float(sim), 4),          # already float → safe
        "match": match,                              # now real bool
        "threshold_used": threshold
    }