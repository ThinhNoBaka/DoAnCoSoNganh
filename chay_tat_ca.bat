@echo off
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
if not exist %PY% (echo Chua co .venv, hay chay tao_moi_truong.bat truoc & pause & exit /b 1)
set LOG=chay_tat_ca_log.txt
echo Cai cong cu chay notebook (nbconvert)...
%PY% -m pip install -q nbconvert nbclient
%PY% -m pip install -q torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
echo Bat dau %date% %time% > %LOG%
%PY% -c "import torch; print(\"torch\", torch.__version__, \"GPU\", torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"KHONG CO\")" >> %LOG% 2>&1
rem Chay tiep tu buoc ghep nguong + kiem thu: .\chay_tat_ca.bat kiem_thu
if /i "%~1"=="kiem_thu" goto kiem_thu
call :run "02_nhanh_hoc_sau\code\1_dba_vi_tri.ipynb" || goto loi
call :run "02_nhanh_hoc_sau\code\2_hang_vi_tri_dung.ipynb" || goto loi
call :run "02_nhanh_hoc_sau\code\3_ve_hinh_truy_xuat.ipynb" || goto loi
call :run "02_nhanh_hoc_sau\code\4_ve_hinh_dba.ipynb" || goto loi
call :run "02_nhanh_hoc_sau\code\5_ve_duong_hoc.ipynb" || goto loi
call :run "03_nhanh_hinh_hoc\2_mask\1_danh_gia_nhan_tay\evaluate_final.ipynb" || goto loi
:kiem_thu
call :run "03_nhanh_hinh_hoc\4_ghep_theo_nguong\ghep_theo_nguong.ipynb" || goto loi
echo ==== 04_kiem_thu\chay_nhom3_vitb.py   (bat dau %time%)
%PY% "04_kiem_thu\chay_nhom3_vitb.py" >> %LOG% 2>&1 || goto loi
call :run "04_kiem_thu\dinh_vi_mot_anh.ipynb" || goto loi
echo XONG TAT CA %date% %time% >> %LOG%
echo.
echo XONG TAT CA.
pause
exit /b 0

:run
echo.
echo ==== %~1   (bat dau %time%)
echo ==== %~1 bat dau %time% >> %LOG%
%PY% -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 "%~1" >> %LOG% 2>&1
if errorlevel 1 (echo ==== LOI o %~1 >> %LOG% & echo ==== LOI o %~1 & exit /b 1)
echo ==== %~1 xong %time% >> %LOG%
echo      xong %time%
exit /b 0

:loi
echo.
echo Co loi, da dung lai. Nhan Claude de xem file %LOG%.
pause
exit /b 1
