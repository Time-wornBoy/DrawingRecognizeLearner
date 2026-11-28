from ultralytics import YOLO

# PT 모델 로드
str_ModelPath = r"D:\001. Source\001. Winform\DrawingRecognizeLearner\dataset\Drawing_YOLO_data.pt"
model = YOLO(str_ModelPath)

# ONNX로 변환
print("PT -> ONNX 변환 중...")
str_OnnxPath = model.export(format='onnx', imgsz=640)

print(f"변환 완료: {str_OnnxPath}")
