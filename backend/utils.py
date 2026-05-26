from PIL import Image, ImageDraw

def get_image_by_path(image_path):
    try:
        return Image.open(image_path).convert("RGB")
    except FileNotFoundError:
        print(f"파일을 찾을 수 없음 '{image_path}'")
        return
    

def draw_detection_result(image, result):
    # 원본 이미지 복사
    output_image = image.copy()
    draw = ImageDraw.Draw(output_image)

    boxes = result["boxes"]
    clip_probs = result["clip_probs"]
    best_idx = result["best_idx"]

    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = map(float, box)

        # best box는 두껍게, 나머지는 얇게
        width = 5 if i == best_idx else 2

        # 박스 그리기
        draw.rectangle(
            [(x1, y1), (x2, y2)],
            outline="red" if i == best_idx else "yellow",
            width=width
        )

        # 표시할 텍스트
        prob = float(clip_probs[i])
        label = f"{prob:.2%}"

        # 텍스트 배경 위치
        text_x = x1
        text_y = max(0, y1 - 22)

        # 텍스트 크기 계산
        bbox = draw.textbbox((text_x, text_y), label)
        draw.rectangle(bbox, fill="red" if i == best_idx else "yellow")

        # 텍스트 출력
        draw.text(
            (text_x, text_y),
            label,
            fill="white" if i == best_idx else "black"
        )

    return output_image