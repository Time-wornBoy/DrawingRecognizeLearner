import os
import sys
import json
from pathlib import Path
from ultralytics import YOLO

# 카테고리 정의
list_Categories = [
    "공간_다목적공간", "공간_엘리베이터홀", "공간_계단실",
    "객체_변기", "객체_세면대", "객체_싱크대", "객체_욕조", "객체_가스레인지",
    "구조_출입문", "구조_창호", "구조_벽체",
    "background",
    "공간_거실", "공간_침실", "공간_주방", "공간_현관", "공간_발코니", 
    "공간_화장실", "공간_실외기실", "공간_드레스룸",
    "OCR", "공간_기타", "공간_엘리베이터"
]

def ConvertYoloResultToCoco(str_ImagePath, str_ModelPath, str_OutputJsonPath, flt_Confidence=0.25):
    """
    YOLO 모델로 이미지를 추론하고 COCO JSON 형식으로 저장
    
    Args:
        str_ImagePath: 추론할 이미지 경로
        str_ModelPath: 학습된 모델 경로 (.pth 또는 .pt)
        str_OutputJsonPath: 출력 JSON 경로
        flt_Confidence: 신뢰도 임계값 (기본 0.25)
    """
    
    print(f"모델 로드 중: {str_ModelPath}")
    model = YOLO(str_ModelPath)
    
    print(f"이미지 추론 중: {str_ImagePath}")
    results = model.predict(str_ImagePath, conf=flt_Confidence, verbose=False)
    
    # 이미지 정보
    result = results[0]
    int_ImageHeight, int_ImageWidth = result.orig_shape
    str_ImageName = os.path.basename(str_ImagePath)
    
    # COCO JSON 구조 생성
    dict_CocoData = {
        "categories": [],
        "images": [],
        "annotations": []
    }
    
    # 카테고리 추가
    for int_Index, str_CategoryName in enumerate(list_Categories):
        dict_CocoData["categories"].append({
            "id": int_Index + 1,
            "name": str_CategoryName
        })
    
    # 이미지 정보 추가
    dict_CocoData["images"].append({
        "id": 1,
        "width": int_ImageWidth,
        "height": int_ImageHeight,
        "file_name": str_ImageName
    })
    
    # 탐지된 객체들을 annotation으로 추가
    int_AnnotationID = 1
    
    for box in result.boxes:
        # YOLO 결과
        arr_Xyxy = box.xyxy[0].cpu().numpy()  # [x1, y1, x2, y2]
        int_ClassID = int(box.cls[0].cpu().numpy())
        flt_ConfidenceScore = float(box.conf[0].cpu().numpy())
        
        # COCO bbox 형식으로 변환 [x, y, width, height]
        flt_X = float(arr_Xyxy[0])
        flt_Y = float(arr_Xyxy[1])
        flt_Width = float(arr_Xyxy[2] - arr_Xyxy[0])
        flt_Height = float(arr_Xyxy[3] - arr_Xyxy[1])
        
        # Segmentation (간단한 bbox 기반)
        list_Segmentation = [[
            flt_X, flt_Y,
            flt_X + flt_Width, flt_Y,
            flt_X + flt_Width, flt_Y + flt_Height,
            flt_X, flt_Y + flt_Height
        ]]
        
        dict_Annotation = {
            "id": int_AnnotationID,
            "image_id": 1,
            "category_id": int_ClassID + 1,  # COCO는 1부터 시작
            "segmentation": list_Segmentation,
            "area": float(flt_Width * flt_Height),
            "bbox": [flt_X, flt_Y, flt_Width, flt_Height],
            "iscrowd": 0,
            "attributes": {
                "confidence": flt_ConfidenceScore,
                "occluded": False
            }
        }
        
        dict_CocoData["annotations"].append(dict_Annotation)
        int_AnnotationID += 1
    
    # JSON 저장
    with open(str_OutputJsonPath, 'w', encoding='utf-8') as file:
        json.dump(dict_CocoData, file, ensure_ascii=False, indent=4)
    
    print(f"JSON 저장 완료: {str_OutputJsonPath}")
    print(f"탐지된 객체 수: {len(dict_CocoData['annotations'])}")
    
    return dict_CocoData

if __name__ == "__main__":
    # 기본 경로 설정
    #str_ModelPath = r"D:\001. Source\001. Winform\DrawingRecognizeLearner\dataset\Drawing_YOLO_best.pt"
    str_ModelPath = r"E:\001. Source\001. Winform\DrawingRecognizeLearner\dataset\Drawing_YOLO_best.pt"
    
    if len(sys.argv) < 2:
        print("사용법: python InferenceYOLO.py <이미지경로> [모델경로] [신뢰도]")
        print("예시: python InferenceYOLO.py drawing.png")
        sys.exit(1)
    
    str_ImagePath = sys.argv[1]
    
    if len(sys.argv) >= 3:
        str_ModelPath = sys.argv[2]
    
    flt_Confidence = 0.25
    if len(sys.argv) >= 4:
        flt_Confidence = float(sys.argv[3])
    
    # 출력 JSON 경로 생성
    str_BaseName = os.path.splitext(str_ImagePath)[0]
    str_OutputJsonPath = str_BaseName + "_result.json"
    
    # 추론 실행
    ConvertYoloResultToCoco(str_ImagePath, str_ModelPath, str_OutputJsonPath, flt_Confidence)
