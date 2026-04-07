# Ward Defect Detection ML API

FastAPI service that combines YOLOv8, BLIP, and Ollama to analyze an uploaded image and return a civic issue summary.

## What it does

1. Reads the uploaded image.
2. Runs YOLOv8 object detection.
3. Generates a BLIP caption.
4. Uses simple rules to infer an issue type and severity.
5. Sends a prompt to Ollama to generate a final report.

## Setup

1. Create and activate the virtual environment.
2. Install dependencies.
3. Start Ollama locally and pull a model such as `llama3.1`.
4. Run the API with Uvicorn.

## Run

```powershell
python -m uvicorn app:app --reload --host 127.0.0.1 --port 8000
```

## Endpoints

- `GET /` returns health information.
- `POST /predict` accepts an image upload and returns detections, caption, issue type, severity, and a generated description.

## Example request

```powershell
curl -X POST "http://127.0.0.1:8000/predict" ^
  -F "file=@sample.jpg" ^
  -F "confidence_threshold=0.5"
```
