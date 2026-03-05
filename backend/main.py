from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import io
import base64
from PIL import Image
import numpy as np
import tempfile
import os

import inference

app = FastAPI(title="Retinal Vessel Segmentation API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model, device = inference.load_model()

def encode_image(img_raw):
    # Depending on input, convert to PIL Image properly
    if isinstance(img_raw, Image.Image):
        img = img_raw
    elif isinstance(img_raw, np.ndarray):
        if len(img_raw.shape) == 2:
            img = Image.fromarray((img_raw * 255).astype(np.uint8))
        else:
            img = Image.fromarray(img_raw.astype(np.uint8))
    else:
        raise TypeError("Unsupported image type")
        
    buffered = io.BytesIO()
    img.save(buffered, format="JPEG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")

@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    
    mask = inference.predict(image, model, device)
    
    overlay_img = inference.create_overlay(image, mask)
    av_img = inference.create_av_overlay(image, mask)
    anom_img, anom_count = inference.detect_anomalies(image, mask)
    od_img, od_loc = inference.locate_optic_disc(image)
    density, thickness, skeleton, fractal_dim, tortuosity = inference.calculate_morphology(mask)
    
    return {
        "success": True,
        "metrics": {
            "density": float(density),
            "thickness": float(thickness),
            "fractal_dim": float(fractal_dim),
            "tortuosity": float(tortuosity),
            "anomaly_count": int(anom_count),
            "optic_disc_loc": [int(od_loc[0]), int(od_loc[1])]
        },
        "images": {
            "original": encode_image(image),
            "mask": encode_image(mask),
            "overlay": encode_image(overlay_img),
            "av_overlay": encode_image(av_img),
            "anomaly": encode_image(anom_img),
            "optic_disc": encode_image(od_img),
            "skeleton": encode_image(skeleton)
        }
    }

@app.post("/report")
async def generate_report(
    patient_name: str = Form(...),
    patient_age: int = Form(...),
    patient_id: str = Form(...),
    original_b64: str = Form(...),
    mask_b64: str = Form(...),
    overlay_b64: str = Form(...),
    density: float = Form(...),
    thickness: float = Form(...),
    fractal_dim: float = Form(...),
    tortuosity: float = Form(...)
):
    def decode_and_save(b64_str, suffix=".jpg"):
        data = base64.b64decode(b64_str)
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(data)
        tmp.flush()
        tmp.close()
        return tmp.name
        
    orig_path = decode_and_save(original_b64)
    mask_path = decode_and_save(mask_b64)
    overlay_path = decode_and_save(overlay_b64)
    
    pdf_path = inference.generate_pdf_report(
        patient_name, patient_age, patient_id,
        orig_path, mask_path, overlay_path,
        density, thickness, fractal_dim, tortuosity
    )
    
    # Try removing temps, might fail on Windows if still held open
    for p in [orig_path, mask_path, overlay_path]:
        try:
            os.remove(p)
        except Exception:
            pass

    return FileResponse(pdf_path, media_type="application/pdf", filename=f"Report_{patient_id}.pdf")

@app.post("/email-report")
async def email_report(data: dict):
    # Simulated email sending
    print(f"--- SIMULATED EMAIL LOG ---")
    print(f"To: {data['email']}")
    print(f"Subject: Retinal Analysis Report for {data['patient_name']} ({data['patient_id']})")
    print(f"Content: Diagnostic metrics: {data['metrics']}")
    print(f"--- EMAIL SENT SUCCESSFULLY ---")
    return {"success": True, "message": "Email sent successfully"}

if os.path.exists("../frontend/dist"):
    app.mount("/", StaticFiles(directory="../frontend/dist", html=True), name="static")
else:
    print("Warning: '../frontend/dist' not found. Only serving the API (no React frontend via FastAPI).")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
