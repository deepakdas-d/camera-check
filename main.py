from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from services.processor import process_image
from services.compare import compare_embeddings
from utils.image import load_image
import numpy as np
from utils.helpers import to_jsonable

app = FastAPI(title="Face Verification API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # restrict in prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/verify")
async def verify(
    image_a: UploadFile = File(...),
    image_b: UploadFile = File(...),
    threshold: float = 0.55
):
    try:
        bytes_a = await image_a.read()
        bytes_b = await image_b.read()
        
        img_a = load_image(bytes_a)
        img_b = load_image(bytes_b)
        
        res_a = process_image(img_a)
        res_b = process_image(img_b)
        
        if not res_a["detected"] or not res_b["detected"]:
            raise HTTPException(400, "One or both images have no detectable face")
        
        comparison = compare_embeddings(
            res_a["embedding"],
            res_b["embedding"],
            threshold=threshold
        )
        
        # Remove raw embedding from response (security + size)
        res_a.pop("embedding", None)
        res_b.pop("embedding", None)
        
        result = {
            "status": "success",
            "image_a": res_a,
            "image_b": res_b,
            "comparison": comparison
        }
        return to_jsonable(result)
    
    except Exception as e:
        raise HTTPException(500, str(e))