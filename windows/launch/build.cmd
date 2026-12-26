@echo off
setlocal EnableExtensions
cd /d "%~dp0\..\.." || exit /b 1
if not exist .work\tmp mkdir .work\tmp
set "TMP=%CD%\.work\tmp"
set "TEMP=%TMP%"
set "PATH=%CD%\.venv\Scripts;%PATH%"
set "SOURCE=.work\upstream\polystrata"
if exist ".work\tools\msvc\setup_x64.bat" call .work\tools\msvc\setup_x64.bat
where cl.exe >nul 2>&1 || (echo Run from the x64 Native Tools prompt or prepare the local MSVC toolchain. & exit /b 1)
where nvcc.exe >nul 2>&1 || (echo CUDA Toolkit not available. & exit /b 1)
if not defined MOE_CUDA_ARCH set "MOE_CUDA_ARCH=native"
if not defined MOE_BUILD_JOBS set "MOE_BUILD_JOBS=4"
if not defined MOE_LOGITS set "MOE_LOGITS=OFF"
set "OPTS=-G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=ON -DCMAKE_CUDA_ARCHITECTURES=%MOE_CUDA_ARCH%"
cmake -S "%SOURCE%\engine" -B build\native %OPTS% -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=%MOE_LOGITS% -DSTRATA_POLY_MINIMAL_UPSTREAM=ON -DSTRATA_POLY_GPU_JOB_POOL=3 || exit /b 1
cmake --build build\native --parallel %MOE_BUILD_JOBS% --target strata-poly || exit /b 1
if not exist build\native\profiles mkdir build\native\profiles
copy /y "%SOURCE%\terminal\data\profiles\qwen4exp-40x256.prof" build\native\profiles\ >nul || exit /b 1
cmake -S "%SOURCE%\terminal\tools\vision" -B build\vision %OPTS% -DSTRATA_VISION_CUDA=ON || exit /b 1
cmake --build build\vision --parallel %MOE_BUILD_JOBS% --target strata-vision || exit /b 1
copy /y build\vision\bin\strata-vision.exe build\native\strata-vision.exe >nul || exit /b 1
if /i "%MOE_LOGITS%"=="ON" (
  cmake --build build\native --parallel %MOE_BUILD_JOBS% --target poly_logits_dump || exit /b 1
)
