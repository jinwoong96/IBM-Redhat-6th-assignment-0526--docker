from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.routers import predict


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(predict.router)

@app.get("/")
def root():
    return {"message": "AI CLIP+YOLO Image Detector"}
