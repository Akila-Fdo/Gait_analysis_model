# NeuroTrack AI Gait Analysis FastAPI

This API is a FastAPI conversion of the provided notebook workflow with the same core gait-analysis logic:
- MediaPipe pose extraction
- Front-view validation using hip X variance
- Clinical gait feature computation
- Clinical text interpretation
- Biomarker visualization dashboard generation

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

## 2. Run API

```bash
uvicorn app:app --reload
```

## 3. Swagger UI

Open:
- http://127.0.0.1:8000/docs

## 4. Endpoints

- `POST /analyze`
  - JSON body:
  ```json
  {
    "input_video": "/absolute/path/to/video.mp4",
    "output_video": "outputs/annotated_gait.mp4",
    "patient_gender": "female"
  }
  ```

- `POST /analyze-upload`
  - Form-data:
    - `video`: file
    - `patient_gender`: `male` or `female`

- `GET /video?path=outputs/annotated_xxx.mp4`
  - Streams an annotated video file.

## Notes

- The API returns:
  - extracted clinical features
  - detected peaks for left/right steps
  - notebook-equivalent interpretation text
  - Base64-encoded dashboard image (`plot_png_base64`)
  - annotated output video path
