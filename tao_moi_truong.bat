@echo off
cd /d "%~dp0"
echo [1/4] Tao moi truong .venv bang Python 3.10
py -3.10 -m venv .venv
if errorlevel 1 (echo Khong tim thay Python 3.10 & pause & exit /b 1)
echo [2/4] Cai torch 2.7.1 + torchvision 0.22.1 cu118
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
echo [3/4] Cai cac thu vien con lai
.venv\Scripts\python -m pip install -r requirements.txt
echo [4/4] Kiem tra
.venv\Scripts\python -c "import torch,numpy,scipy,cv2,shapely,transformers; print(\"OK torch\", torch.__version__, \"cuda\", torch.cuda.is_available())"
pause
