


import os
import tempfile

from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from ml.src.inference.predictor import CattlePredictor

import base64
import io

from PIL import Image
from ml.src.inference.grad_cam import generate_gradcam


app = FastAPI(title="Cattle Breed Classification API")

# Allow React frontend to communicate with backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:5174"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

CHECKPOINT = Path("ml/artifacts/checkpoints/resnet_best.pth")

if not CHECKPOINT.exists():
    raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

predictor = CattlePredictor(
    checkpoint_path=str(CHECKPOINT)
)


@app.get("/")
def home():
    return {
        "message": "Cattle Breed Classification API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "ResNet50",
        "classes": 26
    }



@app.post("/predict")
async def predict_breed(file: UploadFile = File(...)):

    allowed_extensions = {".jpg", ".jpeg", ".png"}

    extension = Path(file.filename or "").suffix.lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, JPEG and PNG images are supported."
        )

    temp_path = None

    try:
        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty."
            )

        if len(contents) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=400,
                detail="Image must be smaller than 10 MB."
            )

        with tempfile.NamedTemporaryFile(
            suffix=extension,
            delete=False
        ) as temp_file:

            temp_file.write(contents)
            temp_path = temp_file.name

        # STEP 1: Normal breed prediction
        result = predictor.predict(temp_path, top_k=3)

        # STEP 2: Generate Grad-CAM
        uploaded_image = Image.open(temp_path).convert("RGB")

        overlay, heatmap, predicted_class = generate_gradcam(
            predictor,
            uploaded_image
        )

        # STEP 3: Convert Grad-CAM overlay to Base64
        buffer = io.BytesIO()

        overlay.save(buffer, format="PNG")

        gradcam_base64 = base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")

        # STEP 4: Return prediction and explanation
        return {
            "predicted_breed": result["predicted_breed"],
            "confidence": result["confidence"],
            "top_k": result["top_k"],
            "inference_time_ms": result["inference_time_ms"],
            "gradcam_image": gradcam_base64
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
