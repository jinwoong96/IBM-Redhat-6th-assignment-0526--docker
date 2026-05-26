import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from ultralytics import YOLO
from transformers import CLIPProcessor, CLIPModel
import time

device = "cuda" if torch.cuda.is_available() else "cpu"


class ClipYoloModel:
    # 모델, 프로세서 정의
    def __init__(self, yolo_name='yolov8n.pt', clip_name='openai/clip-vit-base-patch32'):
        self.yolo_model = YOLO(yolo_name)
        self.clip_model = CLIPModel.from_pretrained(clip_name).to(device)
        self.clip_processor = CLIPProcessor.from_pretrained(clip_name)
        self.exec_times = []

    def get_yolo_boxes(self, image):
        yolo_results = self.yolo_model(image, verbose=False)[0]

        boxes = yolo_results.boxes.xyxy.cpu().numpy() # [x1, y1, x2, y2]
        confs = yolo_results.boxes.conf.cpu().numpy()
        classes = yolo_results.boxes.cls.cpu().numpy()

        if len(boxes) == 0:
            print("탐지한 객체 없음")
            return

        return boxes, confs, classes

    def get_clip_scores(self, image, text, yolo_boxes):
        # yolo로 탐지한 이미지 범위 자름
        cropped_images = []

        for box in yolo_boxes:
            x1, y1, x2, y2 = map(int, box[:4])
            cropped_img = image.crop((x1, y1, x2, y2))
            cropped_images.append(cropped_img)

        # CLIP 유사도 계산 (모든 크롭 이미지 vs 1개의 텍스트 프롬프트)
        inputs = self.clip_processor(
            text=[text],
            images=cropped_images,
            return_tensors="pt",
            padding=True
        ).to(device)

        with torch.no_grad():
            outputs = self.clip_model(**inputs)

        logits_per_image = outputs.logits_per_image
        probs = logits_per_image.softmax(dim=0).cpu().numpy().flatten()

        return probs, cropped_images

    def get_result(self, image, text, top_k=5):
        if image is None:
            return None

        start_time = time.time()

        yolo_boxes, yolo_confs, yolo_classes = self.get_yolo_boxes(image)

        if yolo_boxes is None:
            return None

        clip_probs, cropped_images = self.get_clip_scores(image, text, yolo_boxes)

        best_match_idx = int(np.argmax(clip_probs))
        best_box = yolo_boxes[best_match_idx]
        best_score = clip_probs[best_match_idx]

        end_time = time.time()
        elapsed = end_time - start_time
        self.exec_times.append(elapsed)

        result = {
            "text": text,
            "boxes": yolo_boxes,
            "yolo_confs": yolo_confs,
            "yolo_classes": yolo_classes,
            "clip_probs": clip_probs,
            "cropped_images": cropped_images,
            "best_idx": best_match_idx,
            "best_box": best_box,
            "best_score": best_score,
            "elapsed": elapsed
        }

        return result