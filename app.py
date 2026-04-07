from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from models.yolo_detector import detect_objects
from models.blip_caption import generate_caption
from utils.image_utils import read_image_from_upload
from utils.ollama_client import generate_civic_description
from utils.prompt_builder import build_prompt

app = FastAPI(title="Ward Defect Detection ML API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def health():
    return {"status": "ok", "models": ["YOLOv8", "BLIP", "Ollama"]}


@app.post("/predict")
async def predict_defect(
    file: UploadFile = File(...),
    confidence_threshold: float = 0.5,
):
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty file uploaded")

    cv_img, pil_img = read_image_from_upload(contents)

    detections = detect_objects(cv_img, confidence_threshold)
    caption = generate_caption(pil_img)

    labels = [d["label"] for d in detections]
    caption_lower = caption.lower()
    issue_type = "Unknown"
    severity = "Low"

    if "traffic light" in labels:
        issue_type = "Street Light Issue"
        severity = "Medium"
    elif "car" in labels or "truck" in labels:
        issue_type = "Road Obstruction"
        severity = "Low"
    elif any(word in caption_lower for word in ["trash", "garbage", "waste"]):
        issue_type = "Garbage Issue"
        severity = "Medium"
    elif any(word in caption_lower for word in ["pothole", "damaged road"]):
        issue_type = "Road Damage"
        severity = "High"

    prompt = build_prompt(
        issue_type=issue_type,
        severity=severity,
        blip_caption=caption,
        detections=detections,
    )

    final_description = generate_civic_description(prompt)

    return {
        "issue_type": issue_type,
        "severity": severity,
        "description": final_description,
        "raw_caption": caption,
        "detections": detections,
    }


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=5000, reload=False)
