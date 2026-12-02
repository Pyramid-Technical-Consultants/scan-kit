@echo off
rem One-click Scan Kit dev launcher. Double-click or run from anywhere.
rem Stages the MCP sidecar, builds the wasm plot, starts Vite, and launches
rem the Tauri shell with hot reload. First run is slow (cold cargo compile);
rem after that it's incremental.

cd /d "%~dp0apps\desktop"
if errorlevel 1 (
  echo Cannot find apps\desktop - run this from the scan-kit checkout.
  pause
  exit /b 1
)

where node >nul 2>nul
if errorlevel 1 (
  echo node is not on PATH - install Node.js first.
  pause
  exit /b 1
)

where cargo >nul 2>nul
if errorlevel 1 (
  echo cargo is not on PATH - install Rust first.
  pause
  exit /b 1
)

if not exist node_modules (
  echo Installing npm dependencies - first run only...
  call npm install
  if errorlevel 1 (
    echo npm install failed.
    pause
    exit /b 1
  )
)

rustup target list --installed 2>nul | findstr /c:"wasm32-unknown-unknown" >nul
if errorlevel 1 (
  echo Adding the wasm32 rust target - first run only...
  rustup target add wasm32-unknown-unknown
  if errorlevel 1 (
    echo rustup target add failed.
    pause
    exit /b 1
  )
)

where wasm-bindgen >nul 2>nul
if errorlevel 1 (
  if not exist "%USERPROFILE%\.cargo\bin\wasm-bindgen.exe" (
    echo wasm-bindgen is missing - installing once, this takes a few minutes...
    cargo install wasm-bindgen-cli
    if errorlevel 1 (
      echo cargo install wasm-bindgen-cli failed.
      pause
      exit /b 1
    )
  )
)

echo Launching Scan Kit - close this window to stop the app.
call npm run tauri dev
pause
