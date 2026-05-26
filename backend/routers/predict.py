import os
import io
from fastapi import APIRouter, UploadFile, File
from fastapi.responses import StreamingResponse
from backend.model_instance import model
from backend.utils import get_image_by_path, draw_detection_result

router = APIRouter(prefix="/predict", tags=["Prediction"])

UPLOAD_DIR = "backend/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@router.post("/")
async def predict(text: str, file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as f:
        f.write(await file.read())

    image = get_image_by_path(file_path)

    result = model.get_result(image, text)

    output_image = draw_detection_result(image, result)

    # 이미지를 메모리 버퍼에 저장
    img_bytes = io.BytesIO()
    output_image.save(img_bytes, format="PNG")
    img_bytes.seek(0)

    return StreamingResponse(img_bytes, media_type="image/png")