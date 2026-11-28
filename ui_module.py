import os
import tkinter as tk
from tkinter import ttk, filedialog, scrolledtext
from PIL import Image, ImageTk

class DrawingRecognizeLearnerUI:
    def __init__(self, root, data_converter, trainer):
        self.root = root
        self.root.title("Drawing Recognize Learner By YOLO V11")
        self.root.geometry("730x635")
        
        self.data_converter = data_converter
        self.trainer = trainer
        
        # 변수 초기화
        self.str_TrainPath = tk.StringVar(value=r"D:\000. 업무용 데이터\001. 인식 학습 데이터\001. 학습용 데이터")
        self.str_ValidPath = tk.StringVar(value=r"D:\000. 업무용 데이터\001. 인식 학습 데이터\002. 검증용 데이터")
        self.str_OutputPath = tk.StringVar(value=r"E:\001. Source\001. Winform\DrawingRecognizeLearner\dataset")
        self.int_Epochs = tk.IntVar(value=10)
        self.int_BatchSize = tk.IntVar(value=4)
        self.int_ImageSize = tk.IntVar(value=1024)
        self.is_stopped = False
        
        self.CreateUI()

    def CreateUI(self):
        # 메인 프레임 
        frame_Main = ttk.Frame(self.root, padding="10")
        frame_Main.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 경로 설정
        ttk.Label(frame_Main, text="경로 설정", font=('', 10, 'bold')).grid(row=0, column=0, columnspan=6, sticky=tk.W, pady=5)

        ttk.Label(frame_Main, text="학습(Train) 폴더:").grid(row=1, column=0, sticky=tk.W, pady=5)
        ttk.Entry(frame_Main, textvariable=self.str_TrainPath, width=60).grid(row=1, column=1, columnspan=4, sticky=(tk.W, tk.E), pady=5)
        ttk.Button(frame_Main, text="찾아보기", command=self.SelectTrainPath).grid(row=1, column=5, sticky=tk.E, pady=5)

        ttk.Label(frame_Main, text="검증(Valid) 폴더:").grid(row=2, column=0, sticky=tk.W, pady=5)
        ttk.Entry(frame_Main, textvariable=self.str_ValidPath, width=60).grid(row=2, column=1, columnspan=4, sticky=(tk.W, tk.E), pady=5)
        ttk.Button(frame_Main, text="찾아보기", command=self.SelectValidPath).grid(row=2, column=5, sticky=tk.E, pady=5)

        ttk.Label(frame_Main, text="출력 경로:").grid(row=3, column=0, sticky=tk.W, pady=5)
        ttk.Entry(frame_Main, textvariable=self.str_OutputPath, width=60).grid(row=3, column=1, columnspan=4, sticky=(tk.W, tk.E), pady=5)
        ttk.Button(frame_Main, text="찾아보기", command=self.SelectOutputPath).grid(row=3, column=5, sticky=tk.E, pady=5)
        
        # 구분선
        ttk.Separator(frame_Main, orient='horizontal').grid(row=4, column=0, columnspan=6, sticky=(tk.W, tk.E), pady=10)
        
        # 학습 설정
        ttk.Label(frame_Main, text="학습 설정", font=('', 10, 'bold')).grid(row=5, column=0, columnspan=6, sticky=tk.W, pady=5)
        
        ttk.Label(frame_Main, text="회독(Epoch) :").grid(row=6, column=0, sticky=tk.W, pady=5)
        ttk.Entry(frame_Main, textvariable=self.int_Epochs, width=20).grid(row=6, column=1, sticky=tk.W, pady=5)
        
        ttk.Label(frame_Main, text="동시처리(Batch) :").grid(row=6, column=2, sticky=tk.W, pady=5)
        ttk.Entry(frame_Main, textvariable=self.int_BatchSize, width=20).grid(row=6, column=3, sticky=tk.W, pady=5)
        
        ttk.Label(frame_Main, text="이미지 변환 크기 :").grid(row=6, column=4, sticky=tk.W, pady=5)
        ttk.Entry(frame_Main, textvariable=self.int_ImageSize, width=20).grid(row=6, column=5, sticky=tk.W, pady=5)

        # 구분선
        ttk.Separator(frame_Main, orient='horizontal').grid(row=7, column=0, columnspan=6, sticky=(tk.W, tk.E), pady=10)
        
        # 버튼
        frame_Buttons = ttk.Frame(frame_Main)
        frame_Buttons.grid(row=8, column=0, columnspan=6, pady=10)
        
        ttk.Button(frame_Buttons, text="데이터 변환", command=self.ConvertData, width=20).pack(side=tk.LEFT, padx=5)
        ttk.Button(frame_Buttons, text="학습 시작", command=self.StartTraining, width=20).pack(side=tk.LEFT, padx=5)
        
        # 로그 출력
        ttk.Label(frame_Main, text="LOG", font=('', 10, 'bold')).grid(row=9, column=0, columnspan=6, sticky=tk.W, pady=5)
        
        self.txt_Log = scrolledtext.ScrolledText(frame_Main, width=100, height=20, state='disabled')
        self.txt_Log.grid(row=10, column=0, columnspan=6, pady=5)

        # 그리드 가중치 설정
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        frame_Main.columnconfigure(1, weight=1)
    
    def SelectTrainPath(self):
        str_Path = filedialog.askdirectory(initialdir=self.str_TrainPath.get())
        if str_Path:
            self.str_TrainPath.set(str_Path)
    
    def SelectValidPath(self):
        str_Path = filedialog.askdirectory(initialdir=self.str_ValidPath.get())
        if str_Path:
            self.str_ValidPath.set(str_Path)
    
    def SelectOutputPath(self):
        str_Path = filedialog.askdirectory(initialdir=self.str_OutputPath.get())
        if str_Path:
            self.str_OutputPath.set(str_Path)

    def WriteLog(self, str_Message):
        self.txt_Log.config(state='normal')
        self.txt_Log.insert(tk.END, str_Message + '\n')
        self.txt_Log.see(tk.END)
        self.txt_Log.config(state='disabled')
        self.root.update()
    
    def ConvertData(self):
        self.data_converter.convert_data(
            self.str_TrainPath.get(),
            self.str_ValidPath.get(),
            self.str_OutputPath.get(),
            self.WriteLog
        )

    def StartTraining(self):
        self.is_stopped = False
        self.trainer.start_training(
            self.str_OutputPath.get(),
            self.int_Epochs.get(),
            self.int_BatchSize.get(),
            self.int_ImageSize.get(),
            self.WriteLog
        )
    
    def StopProcess(self):
        self.is_stopped = True
        self.data_converter.stop_conversion()
        self.trainer.stop_training()
        self.WriteLog("중단 요청됨..")