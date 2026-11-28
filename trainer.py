import os
import shutil
import threading
from tkinter import messagebox
from ultralytics import YOLO
import torch
import gc

# CUDA 메모리 할당 최적화
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:512'

class Trainer:
    def __init__(self):
        self.is_stopped = False
    
    def stop_training(self):
        self.is_stopped = True
    
    def start_training(self, str_OutputPath, int_Epochs, int_BatchSize, int_ImageSize, log_callback):
        def run_training():
            try:
                self.is_stopped = False
                log_callback("=" * 50)
                log_callback("모델 훈련 시작")
                log_callback("=" * 50)
                
                if self.is_stopped:
                    log_callback("훈련이 중단되었습니다")
                    return
                
                str_YamlPath = os.path.join(str_OutputPath, "dataset.yaml")
                
                if not os.path.exists(str_YamlPath):
                    log_callback("dataset.yaml 파일이 없습니다. 먼저 데이터 변환을 실행하세요")
                    messagebox.showwarning("경고", "dataset.yaml 파일이 없습니다.\n먼저 데이터 변환을 실행하세요")
                    return
                
                if self.is_stopped:
                    log_callback("훈련이 중단되었습니다")
                    return
                
                str_CustomModelPath = os.path.join(str_OutputPath, "Drawing_YOLO_data.pt")
                
                if os.path.exists(str_CustomModelPath):
                    log_callback("기존 학습된 모델을 로드합니다 (이어서 학습)")
                    model = YOLO(str_CustomModelPath)
                else:
                    log_callback("새로운 모델을 로드합니다")
                    #model = YOLO("yolo11n.pt")
                    model = YOLO("yolo11m.pt")
                
                log_callback(f"훈련 설정: Epochs={int_Epochs}, Batch={int_BatchSize}, ImgSize={int_ImageSize}")
                log_callback("직사각형 학습 모드 활성화 (rect=True)")
                
                # CUDA 메모리 클리어
                log_callback("GPU 메모리 최적화 중...")
                gc.collect()
                torch.cuda.empty_cache()
                
                if self.is_stopped:
                    log_callback("훈련이 중단되었습니다")
                    return
                
                str_ProjectPath = os.path.join(os.path.dirname(str_OutputPath), "runs")
                
                results = model.train(
                    data=str_YamlPath,
                    epochs=int_Epochs,
                    imgsz=int_ImageSize,
                    batch=int_BatchSize,
                    device=0,
                    project=str_ProjectPath,
                    name="drawing_recognition",
                    patience=50,
                    save=True,
                    plots=True,
                    rect=True  # 직사각형 학습 활성화
                )
                
                if self.is_stopped:
                    log_callback("훈련이 중단되었습니다")
                    return
                
                log_callback("=" * 50)
                log_callback("모델 훈련 완료")
                log_callback(f"결과 저장경로: {results.save_dir}")
                
                str_LastModelPath = os.path.join(results.save_dir, "weights", "last.pt")
                str_BestModelPath = os.path.join(results.save_dir, "weights", "best.pt")
                
                if os.path.exists(str_LastModelPath):
                    shutil.copy2(str_LastModelPath, str_CustomModelPath)
                    log_callback(f"연속 학습용 모델 저장: {str_CustomModelPath}")
                
                str_BestModelSavePath = os.path.join(str_OutputPath, "Drawing_YOLO_best.pt")
                if os.path.exists(str_BestModelPath):
                    shutil.copy2(str_BestModelPath, str_BestModelSavePath)
                    log_callback(f"최고 성능 모델 저장: {str_BestModelSavePath}")
                
                log_callback("=" * 50)
                
                if not self.is_stopped:
                    messagebox.showinfo("완료", f"모델 훈련이 완료되었습니다!\n결과: {results.save_dir}\n\n모델 파일: Drawing_YOLO_best.pt")
                
            except Exception as ex:
                if not self.is_stopped:
                    log_callback(f"오류 발생: {str(ex)}")
                    messagebox.showerror("오류", f"훈련 중 오류가 발생했습니다:\n{str(ex)}")
        
        thread = threading.Thread(target=run_training)
        thread.daemon = True
        thread.start()