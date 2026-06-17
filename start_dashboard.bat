@echo off
echo ========================================================
echo   Starting House Price ML Dashboard...
echo   Local Link: http://localhost:5173
echo ========================================================

:: Securely navigate to the dashboard directory using the script's exact path
cd /d "%~dp0house-price-dashboard"

:: Automatically start the server and open the browser once ready
npm run dev -- --open
