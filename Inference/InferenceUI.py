import os
import tkinter as tk
from tkinter import ttk, filedialog, scrolledtext, messagebox
import threading
from InferenceYOLO import ConvertYoloResultToCoco
from PIL import Image, ImageTk

class InferenceUI:
    def __init__(self, root):
        self.root = root
        self.root.title("도면 인식 추론 툴")
        self.root.geometry("800x600")
        
        # 변수 초기화
        self.str_ModelPath = tk.StringVar(value=r"D:\001. Source\001. Winform\DrawingRecognizeLearner\dataset\Drawing_YOLO_data.pt")
        self.str_ImagePath = tk.StringVar(value="")
        self.flt_Confidence = tk.DoubleVar(value=0.25)
        
        self.CreateUI()
    
    def CreateUI(self):
        """UI 생성"""
        # 메인 프레임
        frame_Main = ttk.Frame(self.root, padding="10")
        frame_Main.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 모델 경로
        ttk.Label(frame_Main, text="모델 경로:").grid(row=0, column=0, sticky=tk.W, pady=5)
        ttk.Entry(frame_Main, textvariable=self.str_ModelPath, width=60).grid(row=0, column=1, pady=5)
        ttk.Button(frame_Main, text="찾아보기", command=self.SelectModelPath).grid(row=0, column=2, padx=5, pady=5)
        
        # 이미지 경로
        ttk.Label(frame_Main, text="이미지 경로:").grid(row=1, column=0, sticky=tk.W, pady=5)
        ttk.Entry(frame_Main, textvariable=self.str_ImagePath, width=60).grid(row=1, column=1, pady=5)
        ttk.Button(frame_Main, text="찾아보기", command=self.SelectImagePath).grid(row=1, column=2, padx=5, pady=5)
        
        # 신뢰도 설정
        ttk.Label(frame_Main, text="신뢰도 (0.0 ~ 1.0):").grid(row=2, column=0, sticky=tk.W, pady=5)
        ttk.Entry(frame_Main, textvariable=self.flt_Confidence, width=20).grid(row=2, column=1, sticky=tk.W, pady=5)
        
        # 구분선
        ttk.Separator(frame_Main, orient='horizontal').grid(row=3, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=10)
        
        # 버튼
        frame_Buttons = ttk.Frame(frame_Main)
        frame_Buttons.grid(row=4, column=0, columnspan=3, pady=10)
        
        ttk.Button(frame_Buttons, text="추론 실행", command=self.RunInference, width=20).pack(side=tk.LEFT, padx=5)
        ttk.Button(frame_Buttons, text="결과 폴더 열기", command=self.OpenResultFolder, width=20).pack(side=tk.LEFT, padx=5)
        
        # 로그 출력
        ttk.Label(frame_Main, text="진행 상황", font=('', 10, 'bold')).grid(row=5, column=0, columnspan=3, sticky=tk.W, pady=5)
        
        self.txt_Log = scrolledtext.ScrolledText(frame_Main, width=90, height=20, state='disabled')
        self.txt_Log.grid(row=6, column=0, columnspan=3, pady=5)
        
        # 로고 이미지
        try:
            str_ImagePath = os.path.join(os.path.dirname(os.path.dirname(__file__)), "images", "SKKU_BRIDGE.png")
            if os.path.exists(str_ImagePath):
                img_Logo = Image.open(str_ImagePath)
                flt_Ratio = 150 / img_Logo.width
                int_NewHeight = int(img_Logo.height * flt_Ratio)
                img_Logo = img_Logo.resize((150, int_NewHeight), Image.Resampling.LANCZOS)
                self.photo_Logo = ImageTk.PhotoImage(img_Logo)
                
                lbl_Logo = ttk.Label(frame_Main, image=self.photo_Logo)
                lbl_Logo.grid(row=7, column=0, sticky=tk.W, pady=10)
        except Exception as ex:
            print(f"로고 로드 실패: {ex}")
        
        # 그리드 가중치 설정
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        frame_Main.columnconfigure(1, weight=1)
    
    def SelectModelPath(self):
        """모델 경로 선택"""
        str_Path = filedialog.askopenfilename(
            initialdir=os.path.dirname(self.str_ModelPath.get()),
            filetypes=[("Model files", "*.pth *.pt"), ("All files", "*.*")]
        )
        if str_Path:
            self.str_ModelPath.set(str_Path)
    
    def SelectImagePath(self):
        """이미지 경로 선택"""
        str_Path = filedialog.askopenfilename(
            initialdir=os.path.dirname(self.str_ImagePath.get()) if self.str_ImagePath.get() else "",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.PNG *.JPG"), ("All files", "*.*")]
        )
        if str_Path:
            self.str_ImagePath.set(str_Path)
    
    def OpenResultFolder(self):
        """결과 폴더 열기"""
        str_ImagePath = self.str_ImagePath.get()
        if str_ImagePath and os.path.exists(str_ImagePath):
            str_Folder = os.path.dirname(str_ImagePath)
            os.startfile(str_Folder)
        else:
            messagebox.showwarning("경고", "이미지 경로를 먼저 선택하세요.")
    
    def WriteLog(self, str_Message):
        """로그 출력"""
        self.txt_Log.config(state='normal')
        self.txt_Log.insert(tk.END, str_Message + '\n')
        self.txt_Log.see(tk.END)
        self.txt_Log.config(state='disabled')
        self.root.update()
    
    def RunInference(self):
        """추론 실행"""
        def ExecuteInference():
            try:
                str_ImagePath = self.str_ImagePath.get()
                str_ModelPath = self.str_ModelPath.get()
                flt_Confidence = self.flt_Confidence.get()
                
                # 유효성 검사
                if not str_ImagePath or not os.path.exists(str_ImagePath):
                    self.WriteLog("오류: 이미지 파일을 선택하세요.")
                    messagebox.showwarning("경고", "이미지 파일을 선택하세요.")
                    return
                
                if not str_ModelPath or not os.path.exists(str_ModelPath):
                    self.WriteLog("오류: 모델 파일을 선택하세요.")
                    messagebox.showwarning("경고", "모델 파일을 선택하세요.")
                    return
                
                self.WriteLog("=" * 50)
                self.WriteLog("추론 시작")
                self.WriteLog(f"이미지: {str_ImagePath}")
                self.WriteLog(f"모델: {str_ModelPath}")
                self.WriteLog(f"신뢰도: {flt_Confidence}")
                self.WriteLog("=" * 50)
                
                # 출력 JSON 경로
                str_BaseName = os.path.splitext(str_ImagePath)[0]
                str_OutputJsonPath = str_BaseName + "_result.json"
                
                # 추론 실행
                dict_Result = ConvertYoloResultToCoco(str_ImagePath, str_ModelPath, str_OutputJsonPath, flt_Confidence)
                
                self.WriteLog("=" * 50)
                self.WriteLog("추론 완료")
                self.WriteLog(f"탐지된 객체 수: {len(dict_Result['annotations'])}")
                self.WriteLog(f"결과 저장: {str_OutputJsonPath}")
                self.WriteLog("=" * 50)
                
                messagebox.showinfo("완료", f"추론이 완료되었습니다.\n\n탐지된 객체: {len(dict_Result['annotations'])}개\n결과: {str_OutputJsonPath}\n\nC# WPF 뷰어로 확인하세요.")
                
            except Exception as ex:
                self.WriteLog(f"오류 발생: {str(ex)}")
                messagebox.showerror("오류", f"추론 중 오류가 발생했습니다:\n{str(ex)}")
        
        # 스레드로 실행
        thread = threading.Thread(target=ExecuteInference)
        thread.daemon = True
        thread.start()

def Main():
    """메인 함수"""
    root = tk.Tk()
    app = InferenceUI(root)
    root.mainloop()

if __name__ == "__main__":
    Main()
