# DrawingRecognizeLearner

건축 도면 이미지에서 공간, 구조 요소, 설비 객체를 탐지하는 **YOLO11 기반 학습·추론 도구**입니다. Python과 Tkinter로 구성되어 있으며, 이미지별 COCO 형식의 주석을 YOLO 학습 데이터로 변환하고 모델 학습과 단일 이미지 추론을 실행할 수 있습니다.

## 주요 기능

- **데이터 변환**: 이미지와 JSON 파일을 찾아 YOLO 형식의 라벨과 `dataset.yaml`을 생성합니다.
- **모델 학습**: YOLO11m 또는 이전에 저장한 가중치를 사용하며, Epoch·Batch·입력 이미지 크기를 화면에서 설정합니다.
- **모델 저장**: 마지막 학습 가중치와 검증 기준 최적 가중치를 별도 파일로 저장합니다.
- **이미지 추론**: GUI 또는 명령줄에서 도면 이미지 한 장을 분석하고 COCO 구조의 JSON으로 저장합니다.
- **ONNX 변환**: 학습한 `.pt` 모델을 ONNX 형식으로 내보내는 스크립트를 제공합니다.

현재 구현은 바운딩 박스 기반 객체 탐지입니다. 클래스 목록에 `OCR`이 있지만 문자 내용을 읽는 기능은 구현되어 있지 않습니다. 추론 JSON의 `segmentation`도 탐지 박스의 네 꼭짓점으로 구성되며, 실제 객체 윤곽을 추정한 마스크는 아닙니다.

## 폴더 구조

```text
DrawingRecognizeLearner/
├── README.md
├── LICENSE.txt
├── DrawingRecognizeLearner.sln
├── DrawingRecognizeLearner/
│   ├── DrawingRecognizeLearner.pyproj
│   ├── main.py                     # 학습 GUI 진입점
│   ├── ui_module.py                # 경로·학습 설정 및 로그 화면
│   ├── data_converter.py           # COCO → YOLO 변환 및 클래스 정의
│   ├── trainer.py                  # YOLO 학습 및 가중치 저장
│   └── Inference/
│       ├── InferenceUI.py          # 추론 GUI 진입점
│       ├── InferenceYOLO.py        # 추론 및 COCO JSON 저장
│       └── ConvertToONNX.py        # PT → ONNX 변환
├── dataset/                       # 데이터셋·모델 저장 위치 예시
│   └── dataset.yaml
└── runs/                          # 학습 결과 저장 위치 예시
```

이 문서에서 **프로젝트 루트**는 `DrawingRecognizeLearner.sln`이 있는 폴더입니다. 데이터셋 출력 경로는 학습 화면에서 변경할 수 있습니다.

## 실행 환경 및 설치

- Windows 데스크톱 환경을 기준으로 안내합니다. 추론 화면의 결과 폴더 열기는 Windows의 `os.startfile()`을 사용합니다.
- Python과 Tkinter가 필요합니다. 아래 가상환경 생성 예시는 Python 3.12를 기준으로 합니다.
- 주요 패키지는 `ultralytics`, `torch`, `Pillow`입니다.
- **현재 학습 코드는 `device=0`으로 고정되어 있어 CUDA를 사용할 수 있는 NVIDIA GPU와 CUDA 지원 PyTorch가 필요합니다.** CPU 학습을 선택하는 화면은 없습니다.
- Visual Studio는 선택 사항입니다. 솔루션을 사용할 경우 Python 개발 도구와 사용할 Python 환경을 설정합니다.

현재 프로젝트에는 패키지 버전을 고정한 `requirements.txt` 또는 `pyproject.toml`이 없습니다. 아래 내용은 설치 절차이며, 특정 패키지 버전 조합의 실행 검증 결과는 아닙니다.

### 1. 가상환경 생성

프로젝트 루트에서 PowerShell을 열고 실행합니다. 경로가 다르면 첫 번째 명령을 변경합니다.

```powershell
Set-Location 'D:\Dev\000_Repository\DrawingRecognizeLearner'
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

이후 명령은 가상환경의 실행 파일을 직접 사용하므로 별도의 활성화 명령이 필요하지 않습니다.

### 2. PyTorch 및 패키지 설치

[PyTorch 공식 설치 안내](https://pytorch.org/get-started/locally/)에서 Windows, Pip, Python 및 GPU 환경에 맞는 CUDA 항목을 선택합니다. 안내된 명령의 `pip` 또는 `pip3` 부분을 `.\.venv\Scripts\python.exe -m pip`로 바꾸어 같은 가상환경에 설치합니다.

PyTorch 설치 후 나머지 패키지를 설치합니다. CUDA 환경에서는 PyTorch를 먼저 설치하도록 [Ultralytics 공식 설치 안내](https://docs.ultralytics.com/quickstart/)에서도 설명합니다.

```powershell
.\.venv\Scripts\python.exe -m pip install ultralytics Pillow
.\.venv\Scripts\python.exe -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU count:', torch.cuda.device_count())"
.\.venv\Scripts\python.exe -m tkinter
```

학습 전에 `CUDA available: True`와 1개 이상의 GPU가 표시되는지 확인합니다. 마지막 명령은 Tkinter 확인 창을 엽니다.

## 학습 데이터 준비

학습용 폴더와 검증용 폴더를 **각각 준비**합니다. 프로그램이 두 데이터셋을 자동으로 분할하지는 않습니다.

```text
source_data/
├── train/
│   ├── drawing_001.png
│   └── drawing_001.json
└── valid/
    ├── drawing_002.jpg
    └── drawing_002.json
```

변환기가 기대하는 조건은 다음과 같습니다.

- 이미지 확장자는 `.png`, `.jpg`, `.jpeg`이며, 확장자의 대소문자는 구분하지 않습니다.
- 이미지와 JSON은 확장자를 제외한 파일 이름이 같아야 합니다. 하위 폴더도 탐색하며, 서로 다른 하위 폴더에 있어도 이름이 같으면 연결됩니다.
- **각 학습용·검증용 폴더 내부에서 기본 파일 이름이 중복되지 않아야 합니다.** 경로를 제외한 이름으로 연결하므로 중복 파일은 누락되거나 다른 주석과 연결될 수 있습니다.
- 전체 폴더 경로에 `OCR` 문자열이 포함된 경로는 대소문자 구분 없이 제외됩니다.
- JSON 한 개는 이미지 한 장에 대응해야 합니다. 현재 코드는 `images[0]`의 크기와 모든 `annotations`를 사용하며, `image_id`별로 주석을 나누지 않습니다.
- `bbox`는 픽셀 단위의 `[왼쪽 X, 위쪽 Y, 너비, 높이]`입니다. 이미지 크기는 실제 이미지와 일치해야 하며, 박스는 이미지 범위 안에 있어야 합니다.
- 입력 `category_id`는 아래 클래스 순서에 맞는 **1~23**이어야 합니다. 변환기는 JSON의 `categories`를 읽어 자동 매핑하지 않고 `category_id - 1`을 YOLO 클래스 ID로 사용합니다.

### 입력 JSON 예시

다음은 변환에 사용하는 필수 필드를 포함한 단일 이미지 예시입니다.

```json
{
  "images": [
    {
      "id": 1,
      "file_name": "drawing_001.png",
      "width": 1000,
      "height": 800
    }
  ],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 4,
      "bbox": [100, 200, 80, 120]
    }
  ]
}
```

위 박스는 `객체_변기`에 해당하며, YOLO 라벨은 다음 값으로 변환됩니다.

```text
3 0.14 0.325 0.08 0.15
```

순서는 `클래스 ID 중심 X 중심 Y 너비 높이`이며, 좌표와 크기는 이미지 너비·높이로 나눈 정규화 값입니다.

### 학습 클래스

`data_converter.py`에 정의된 순서입니다. 왼쪽 번호는 입력 JSON의 `category_id`이며, YOLO 라벨에서는 이 값에서 1을 뺍니다. 클래스 이름은 현재 코드의 표기를 그대로 사용합니다.

```text
 1  공간_거실욕실주방
 2  공간_현관베이샤워
 3  공간_계단실
 4  객체_변기
 5  객체_세면대
 6  객체_싱크대
 7  객체_욕조
 8  객체_가스레인지
 9  구조_출입문
10  구조_창호
11  구조_벽체
12  background
13  공간_거실
14  공간_침실
15  공간_주방
16  공간_욕실
17  공간_발코니
18  공간_현관
19  공간_기타외부
20  공간_엘리베이터
21  OCR
22  공간_기타
23  공간_현관베이샤
```

`background`도 현재 구현에서는 클래스 목록에 포함됩니다. 클래스 이름을 변경하거나 순서를 조정할 때에는 원본 주석, 데이터셋 설정, 모델, 추론 코드의 대응 관계를 함께 확인해야 합니다.

## 데이터 변환 및 학습

프로젝트 루트에서 실행합니다. 학습 시 기본 모델을 상대 경로로 찾으므로 소스 폴더로 이동하여 시작합니다.

```powershell
Push-Location .\DrawingRecognizeLearner
..\.venv\Scripts\python.exe .\main.py
Pop-Location
```

1. **학습(Train) 폴더**와 **검증(Valid) 폴더**를 선택합니다.
2. **출력 경로**를 지정합니다. 예: `D:\Dev\000_Repository\DrawingRecognizeLearner\dataset`
3. **데이터 변환**을 누르고 완료 메시지 및 로그의 학습·검증 파일 수를 확인합니다.
4. 학습 설정을 입력합니다. 화면 기본값은 **Epoch 10, Batch 4, 이미지 크기 1024**입니다.
5. 변환 완료 후 **학습 시작**을 누릅니다. 진행 중에는 같은 작업을 중복 실행하지 않습니다.
6. 완료 후 로그에 표시되는 결과 경로와 모델 파일을 확인합니다.

화면에 기본으로 입력된 경로는 기존 개발 환경의 절대 경로입니다. 실행할 PC에 맞게 세 경로를 다시 선택해야 합니다. 함께 있는 `dataset/dataset.yaml`에도 이전 환경의 경로가 들어 있으므로, 현재 출력 경로에서 데이터 변환을 실행하여 다시 생성합니다.

### 생성되는 파일

출력 경로를 프로젝트 루트의 `dataset`으로 선택한 경우의 예시입니다.

```text
dataset/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
├── dataset.yaml
├── Drawing_YOLO_data.pt            # 학습 완료 후 last.pt 복사본
└── Drawing_YOLO_best.pt            # 학습 완료 후 best.pt 복사본

runs/
└── drawing_recognition*/          # 실제 폴더명은 학습 로그에서 확인
    └── weights/
        ├── last.pt
        └── best.pt
```

학습 결과 폴더는 **출력 경로의 상위 폴더 아래 `runs`**에 생성됩니다. 변환할 때 기존 출력 폴더를 초기화하지 않으므로, 다른 데이터셋을 사용할 때에는 새 출력 폴더를 지정하여 이전 파일이 섞이지 않게 합니다. 같은 이름의 이미지·라벨과 학습 완료 후 저장하는 모델 파일은 덮어쓸 수 있습니다.

### 학습 동작

- 출력 폴더에 `Drawing_YOLO_data.pt`가 있으면 해당 가중치를 불러옵니다. 없으면 `yolo11m.pt`를 사용합니다. 기본 모델 파일이 로컬에 없으면 다운로드에 인터넷 연결이 필요할 수 있습니다.
- 기존 가중치를 불러와도 `resume=True`는 사용하지 않습니다. 이전 Epoch와 옵티마이저 상태를 그대로 복원하는 재개 기능으로 보아서는 안 됩니다.
- 학습 코드에는 `rect=True`, `patience=50`, `save=True`, `plots=True`가 설정되어 있습니다.
- GPU 메모리가 부족하면 화면에서 Batch 값을 먼저 줄이고, 필요하면 이미지 크기를 낮춥니다.
- 내부에 중단 관련 함수가 있지만 현재 화면에는 중단 버튼이 없습니다. 학습 중 즉시 중단과 중단 시 모델 보존을 보장하는 기능은 구현되어 있지 않습니다.

## 이미지 추론

**결과를 사용하기 전에 클래스 매핑을 확인해야 합니다.** `InferenceYOLO.py`는 모델의 클래스 이름 대신 별도로 정의한 `list_Categories`를 JSON에 기록합니다. 이 목록은 학습용 `data_converter.py`와 일부 이름·순서가 다릅니다. 예를 들어 입력 클래스 ID 16은 학습 코드에서 `공간_욕실`, 추론 JSON에서는 `공간_현관`으로 정의되어 있습니다. 현재 상태에서는 탐지 결과에 다른 클래스 이름이 붙을 수 있습니다.

### GUI 실행

프로젝트 루트에서 실행합니다.

```powershell
.\.venv\Scripts\python.exe .\DrawingRecognizeLearner\Inference\InferenceUI.py
```

1. **모델 경로**에서 사용할 YOLO `.pt` 모델을 선택합니다. 학습 결과를 확인할 때에는 `Drawing_YOLO_best.pt`를 선택할 수 있습니다.
2. **이미지 경로**에서 도면 이미지를 선택합니다.
3. **신뢰도**를 0.0~1.0 범위로 입력합니다. 기본값은 `0.25`입니다.
4. **추론 실행**을 누릅니다.
5. **결과 폴더 열기**로 생성된 JSON을 확인합니다.

### 명령줄 실행

프로젝트 루트에서 이미지 경로, 모델 경로, 신뢰도 순으로 전달합니다. 아래 이미지 경로는 실제 파일로 변경합니다.

```powershell
.\.venv\Scripts\python.exe .\DrawingRecognizeLearner\Inference\InferenceYOLO.py 'D:\Drawings\sample.png' '.\dataset\Drawing_YOLO_best.pt' 0.25
```

모델 경로를 생략하면 코드에 고정된 이전 개발 환경의 경로를 사용하므로, 명령줄에서는 모델 경로를 명시하는 편이 좋습니다. 추론 코드는 학습 코드와 달리 `device`를 지정하지 않으며, 장치 선택은 Ultralytics에 맡깁니다.

### 추론 결과

입력 이미지가 `sample.png`이면 같은 폴더에 `sample_result.json`을 저장합니다. 동일한 이름의 결과가 있으면 덮어씁니다.

- `categories`: 추론 코드에 정의된 클래스 ID와 이름
- `images`: 입력 이미지의 이름과 원본 크기
- `annotations`: 탐지 객체별 클래스 ID, 픽셀 단위 `bbox`, 박스 기반 `segmentation`, 면적
- `annotations[].attributes.confidence`: 객체별 신뢰도

현재 추론 GUI는 결과 이미지 미리보기를 제공하지 않습니다. 완료 메시지에 안내되는 C# WPF 뷰어도 이 프로젝트에는 포함되어 있지 않습니다.

## ONNX 내보내기

`Inference/ConvertToONNX.py`는 코드에 지정된 모델을 `imgsz=640`으로 내보냅니다. 모델 경로가 이전 개발 환경의 절대 경로로 고정되어 있고 명령줄 인자를 받지 않습니다.

모델 경로를 직접 전달하려면 프로젝트 루트에서 Ultralytics CLI를 사용할 수 있습니다. 아래 명령은 `Drawing_YOLO_best.pt`를 대상으로 합니다. [공식 내보내기 안내](https://docs.ultralytics.com/modes/export/)에서 지원 옵션을 확인할 수 있습니다.

```powershell
.\.venv\Scripts\yolo.exe export model='.\dataset\Drawing_YOLO_best.pt' format=onnx imgsz=640
```

변환 중 ONNX 관련 추가 패키지가 필요할 수 있습니다. 실제 저장 위치는 명령 출력에서 확인합니다. 현재 프로젝트에는 내보낸 ONNX 모델을 사용하는 별도 추론 프로그램은 포함되어 있지 않습니다.

## 문제 해결

- **`dataset.yaml 파일이 없습니다`**: 학습 화면에서 지정한 출력 폴더에 데이터 변환을 먼저 실행합니다.
- **변환된 파일 수가 0개입니다**: 이미지와 JSON의 이름, 지원 확장자, 선택한 폴더 및 전체 경로에 `OCR`이 포함되었는지 확인합니다. 파일이 0개여도 YAML과 완료 메시지가 생성될 수 있으므로 로그의 개수를 확인합니다.
- **CUDA 또는 GPU 관련 오류가 발생합니다**: 같은 가상환경의 `torch.cuda.is_available()` 결과와 CUDA 지원 PyTorch 설치 상태를 확인합니다. 현재 학습 코드는 GPU 0을 요구합니다.
- **GPU 메모리 부족 오류가 발생합니다**: Batch 값을 줄인 뒤 필요하면 이미지 크기를 낮춥니다.
- **모델 또는 데이터 경로를 찾지 못합니다**: 화면의 기본 경로, CLI 모델 인자, `dataset.yaml`의 `path`가 현재 PC의 실제 경로인지 확인합니다.
- **추론 결과의 클래스 이름이 예상과 다릅니다**: 학습 데이터의 클래스 순서와 `InferenceYOLO.py`의 클래스 목록을 확인합니다. 현재 두 목록에는 불일치가 있습니다.

## 라이선스

프로젝트에 포함된 라이선스 전문은 [LICENSE.txt](LICENSE.txt)에서 확인할 수 있습니다. 외부 라이브러리, 모델 가중치 및 학습 데이터의 이용 조건은 각 배포처에서 별도로 확인합니다.
