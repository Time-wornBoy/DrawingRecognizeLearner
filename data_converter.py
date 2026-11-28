import os
import json
import shutil
import threading
from tkinter import messagebox

class DataConverter:
    def __init__(self):
        self.is_stopped = False
        self.list_Categories = [
            "공간_거실욕실주방", "공간_현관베이샤워", "공간_계단실",
            "객체_변기", "객체_세면대", "객체_싱크대", "객체_욕조", "객체_가스레인지",
            "구조_출입문", "구조_창호", "구조_벽체",
            "background",
            "공간_거실", "공간_침실", "공간_주방", "공간_욕실", "공간_발코니", 
            "공간_현관", "공간_기타외부", "공간_엘리베이터",
            "OCR", "공간_기타", "공간_현관베이샤"
        ]
    
    def stop_conversion(self):
        self.is_stopped = True
    
    def convert_coco_to_yolo(self, flt_X, flt_Y, flt_Width, flt_Height, int_ImageWidth, int_ImageHeight):
        flt_XCenter = (flt_X + flt_Width / 2) / int_ImageWidth
        flt_YCenter = (flt_Y + flt_Height / 2) / int_ImageHeight
        flt_NormalizedWidth = flt_Width / int_ImageWidth
        flt_NormalizedHeight = flt_Height / int_ImageHeight
        
        return flt_XCenter, flt_YCenter, flt_NormalizedWidth, flt_NormalizedHeight
    
    def process_json_file(self, str_JsonPath, str_ImagePath, str_OutputLabelPath):
        with open(str_JsonPath, 'r', encoding='utf-8') as file:
            dict_Data = json.load(file)
        
        int_ImageWidth = dict_Data['images'][0]['width']
        int_ImageHeight = dict_Data['images'][0]['height']
        
        list_Lines = []
        for dict_Annotation in dict_Data['annotations']:
            int_CategoryID = dict_Annotation['category_id'] - 1
            list_Bbox = dict_Annotation['bbox']
            
            flt_XCenter, flt_YCenter, flt_Width, flt_Height = self.convert_coco_to_yolo(
                list_Bbox[0], list_Bbox[1], list_Bbox[2], list_Bbox[3],
                int_ImageWidth, int_ImageHeight
            )
            
            str_Line = f"{int_CategoryID} {flt_XCenter} {flt_YCenter} {flt_Width} {flt_Height}\n"
            list_Lines.append(str_Line)
        
        with open(str_OutputLabelPath, 'w') as file:
            file.writelines(list_Lines)

    def prepare_dataset(self, str_OutputPath, log_callback):
        log_callback("데이터셋 폴더 생성 중..")
        
        list_Folders = [
            os.path.join(str_OutputPath, "images", "train"),
            os.path.join(str_OutputPath, "images", "val"),
            os.path.join(str_OutputPath, "labels", "train"),
            os.path.join(str_OutputPath, "labels", "val")
        ]
        
        for str_Folder in list_Folders:
            os.makedirs(str_Folder, exist_ok=True)
        
        log_callback("폴더 생성 완료")
    
    def get_file_pairs_from_folder(self, str_FolderPath, log_callback):
        """폴더 내의 모든 하위 폴더에서 JSON과 이미지 파일 쌍을 찾음 (OCR 폴더 제외)"""
        log_callback(f"폴더 스캔 중: {str_FolderPath}")
        
        dict_JsonFiles = {}
        dict_ImageFiles = {}
        int_SkippedOCR = 0
        
        # 모든 하위 폴더 순회
        for str_Root, list_Dirs, list_Files in os.walk(str_FolderPath):
            # OCR이 포함된 폴더 건너뛰기
            if 'OCR' in str_Root.upper():
                int_SkippedOCR += len([f for f in list_Files if f.endswith('.json')])
                log_callback(f"OCR 폴더 제외: {str_Root}")
                continue
            
            for str_File in list_Files:
                str_FullPath = os.path.join(str_Root, str_File)
                str_BaseName = os.path.splitext(str_File)[0]
                str_Extension = os.path.splitext(str_File)[1].lower()
                
                if str_Extension == '.json':
                    dict_JsonFiles[str_BaseName] = str_FullPath
                elif str_Extension in ['.png', '.jpg', '.jpeg']:
                    dict_ImageFiles[str_BaseName] = str_FullPath
        
        # JSON과 이미지 파일 매칭
        list_Pairs = []
        for str_BaseName in dict_JsonFiles.keys():
            if str_BaseName in dict_ImageFiles:
                list_Pairs.append((dict_JsonFiles[str_BaseName], dict_ImageFiles[str_BaseName], str_BaseName))
        
        log_callback(f"발견된 파일 쌍: {len(list_Pairs)}개 (OCR 파일 {int_SkippedOCR}개 제외)")
        return list_Pairs
    
    def copy_files_to_output(self, list_Files, str_OutputPath, str_Type, log_callback):
        """파일들을 출력 폴더로 복사 (train 또는 val)"""
        log_callback(f"{str_Type} 데이터 처리 중..")
        
        if self.is_stopped:
            log_callback("데이터 변환이 중단되었습니다")
            return
        
        for int_Index, (str_JsonPath, str_ImagePath, str_BaseName) in enumerate(list_Files):
            if self.is_stopped:
                log_callback("데이터 변환이 중단되었습니다")
                return
                
            if int_Index % 100 == 0:
                log_callback(f"{str_Type} 파일 처리 중.. {int_Index}/{len(list_Files)}")
            
            # 이미지 파일 확장자 확인
            str_ImageExtension = os.path.splitext(str_ImagePath)[1]
            
            # 이미지 복사
            str_DestImagePath = os.path.join(str_OutputPath, "images", str_Type, str_BaseName + str_ImageExtension)
            shutil.copy2(str_ImagePath, str_DestImagePath)
            
            # 라벨 변환 및 저장
            str_DestLabelPath = os.path.join(str_OutputPath, "labels", str_Type, str_BaseName + '.txt')
            self.process_json_file(str_JsonPath, str_ImagePath, str_DestLabelPath)
        
        log_callback(f"{str_Type} 파일 복사 완료")
    
    def create_dataset_yaml(self, str_OutputPath, log_callback):
        log_callback("dataset.yaml 생성 중..")
        
        str_YamlPath = os.path.join(str_OutputPath, "dataset.yaml")
        
        str_Content = f"""path: {str_OutputPath}
train: images/train
val: images/val

nc: {len(self.list_Categories)}
names: {self.list_Categories}
"""
        
        with open(str_YamlPath, 'w', encoding='utf-8') as file:
            file.write(str_Content)
        
        log_callback("dataset.yaml 생성 완료")

    def convert_data(self, str_TrainPath, str_ValidPath, str_OutputPath, log_callback):
        def run_conversion():
            try:
                self.is_stopped = False
                log_callback("=" * 50)
                log_callback("데이터 변환 시작 (OCR 데이터 제외)")
                log_callback("=" * 50)
                
                if self.is_stopped:
                    log_callback("데이터 변환이 중단되었습니다")
                    return
                
                # 폴더 생성
                self.prepare_dataset(str_OutputPath, log_callback)
                
                if self.is_stopped:
                    log_callback("데이터 변환이 중단되었습니다")
                    return
                
                # 학습 데이터 처리
                list_TrainFiles = self.get_file_pairs_from_folder(str_TrainPath, log_callback)
                if len(list_TrainFiles) == 0:
                    log_callback(f"학습 폴더에서 파일을 찾을 수 없습니다: {str_TrainPath}")
                else:
                    self.copy_files_to_output(list_TrainFiles, str_OutputPath, "train", log_callback)
                
                if self.is_stopped:
                    log_callback("데이터 변환이 중단되었습니다")
                    return
                
                # 검증 데이터 처리
                list_ValidFiles = self.get_file_pairs_from_folder(str_ValidPath, log_callback)
                if len(list_ValidFiles) == 0:
                    log_callback(f"검증 폴더에서 파일을 찾을 수 없습니다: {str_ValidPath}")
                else:
                    self.copy_files_to_output(list_ValidFiles, str_OutputPath, "val", log_callback)
                
                if self.is_stopped:
                    log_callback("데이터 변환이 중단되었습니다")
                    return
                
                # YAML 파일 생성
                self.create_dataset_yaml(str_OutputPath, log_callback)
                
                log_callback("=" * 50)
                log_callback("데이터 변환 완료")
                log_callback(f"학습 데이터: {len(list_TrainFiles)}개")
                log_callback(f"검증 데이터: {len(list_ValidFiles)}개")
                log_callback("=" * 50)
                
                if not self.is_stopped:
                    messagebox.showinfo("완료", "데이터 변환이 완료되었습니다")
                
            except Exception as ex:
                if not self.is_stopped:
                    log_callback(f"오류 발생: {str(ex)}")
                    messagebox.showerror("오류", f"데이터 변환 중 오류가 발생했습니다:\n{str(ex)}")
        
        thread = threading.Thread(target=run_conversion)
        thread.daemon = True
        thread.start()