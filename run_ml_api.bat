@echo off
cd /d "%~dp0"
echo ============================================================
echo   Kalta Farm Melon ML API (100%% Mandiri - OpenCV + sklearn)
echo ============================================================
echo   Endpoint lokal : http://localhost:8000
echo   Docs Swagger   : http://localhost:8000/docs
echo.
echo   Alamat IP LAN laptop ini (masukkan ke aplikasi Flutter):
for /f "tokens=2 delims=:" %%a in ('ipconfig ^| findstr /i "IPv4"') do (
    echo     http://%%a:8000
)
echo ============================================================
echo.
python -m uvicorn api_server:app --host 0.0.0.0 --port 8000
pause
