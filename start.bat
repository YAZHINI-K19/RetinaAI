@echo off
color 0A
echo ========================================================
echo Starting Retinal Blood Vessel Segmentation Application...
echo ========================================================
echo.

echo [1/2] Starting Python Backend Server (FastAPI) on Port 8000...
start cmd.exe /k "title Backend Server && cd backend && python -m uvicorn main:app --reload --host 0.0.0.0 --port 8000"

echo [2/2] Starting React Frontend Server (Vite)...
start cmd.exe /k "title Frontend Server && cd frontend && npm run dev"

echo.
echo Both servers have been launched in separate terminal windows.
echo - The backend is running at http://localhost:8000
echo - The frontend link will appear in its terminal (usually http://localhost:5173)
echo.
pause
