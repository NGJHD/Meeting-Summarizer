@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

rem ---------------------------------------------------------------------------
rem  Meeting Summariser - model downloader
rem
rem  Run this ONCE on a machine that has internet access, then copy the whole
rem  folder to the offline machine. The application itself never touches the
rem  network; this script exists only so the models do not have to ship inside
rem  the folder.
rem
rem  Needs curl.exe and tar.exe, both included with Windows 10 1803 and later.
rem ---------------------------------------------------------------------------

echo.
echo   Meeting Summariser - downloading models
echo   ---------------------------------------
echo.
echo   Total download: about 40 GB - the Python runtime, ffmpeg, 6 models
echo   and the inference binaries for every graphics vendor.
echo   This will take a while.
echo   Already-downloaded files are skipped, so it is safe to re-run
echo   this script if the connection drops.
echo.

if not exist "models" mkdir "models"

where curl.exe >nul 2>&1
if errorlevel 1 (
  echo   ERROR: curl.exe was not found.
  echo   It ships with Windows 10 version 1803 and later. On an older
  echo   version, download the five files listed in BUILD_NOTES.md by hand.
  echo.
  pause
  exit /b 1
)

set "FAILED="

rem  Every URL below is pinned to an exact revision -- a HuggingFace commit SHA
rem  or a GitHub release tag -- never to a branch head. `resolve/main` would let
rem  an upstream re-upload silently hand a new machine different weights from
rem  the ones every measurement in BUILD_NOTES.md was taken against, and the
rem  size check would not catch it. To move to a newer model, change the SHA
rem  here deliberately and re-measure.
rem
rem  get <target file> <minimum size in bytes> <url> <description>
call :get "models\ggml-large-v3-turbo.bin" 1500000000 ^
  "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-large-v3-turbo.bin?download=true" ^
  "Speech recognition model - 1.6 GB"

call :get "models\ggml-silero-v5.1.2.bin" 800000 ^
  "https://huggingface.co/ggml-org/whisper-vad/resolve/9ffd54a1e1ee413ddf265af9913beaf518d1639b/ggml-silero-v5.1.2.bin?download=true" ^
  "Voice activity detector - 1 MB"

call :get "models\speaker-embedding.onnx" 90000000 ^
  "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/nemo_en_titanet_large.onnx" ^
  "Speaker embedding model - 97 MB"

rem  Forced alignment. torchaudio's WAV2VEC2_ASR_BASE_960H exported to ONNX by
rem  tools\export_align_onnx.py -- torchaudio ships no .onnx, so like the
rem  Vulkan whisper build this is hosted on our own releases. English only; the
rem  app skips the stage for any other language rather than aligning to the
rem  wrong phonemes. Without it the pipeline still runs on whisper's own DTW
rem  timings, which is what shipped before 1.2.0.
call :get_optional "models\wav2vec2-align.onnx" 350000000 ^
  "https://github.com/NGJHD/Meeting-Summarizer/releases/download/align-wav2vec2-base-960h/wav2vec2-align.onnx" ^
  "Word alignment model - 360 MB"

call :get_optional "models\wav2vec2-align.json" 200 ^
  "https://github.com/NGJHD/Meeting-Summarizer/releases/download/align-wav2vec2-base-960h/wav2vec2-align.json" ^
  "Word alignment labels - 1 KB"

rem  One language model, in two files: llama.cpp is given the first and opens
rem  the second (the per-layer n-gram table) from the same folder itself. The
rem  app places it to fit whatever card it finds, from 8 GB up, so there is no
rem  second, smaller model any more (BUILD_NOTES 9az).
call :get "models\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" 24700000000 ^
  "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf?download=true" ^
  "Language model, part 1 of 2 - 24.7 GB, this is the long one"

call :get "models\Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf" 11500000000 ^
  "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf?download=true" ^
  "Language model, part 2 of 2 - 11.5 GB"

rem  The speaker segmentation model is only published inside an archive.
if exist "models\segmentation-3.0.onnx" (
  echo   [skip] Speaker segmentation model - already present
) else (
  echo   [....] Speaker segmentation model ^(7 MB^)
  curl.exe -L --fail --retry 5 --retry-delay 5 -# ^
    -o "models\_segmentation.tar.bz2" ^
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
  if errorlevel 1 (
    echo   [FAIL] Speaker segmentation model
    set "FAILED=1"
  ) else (
    tar -xf "models\_segmentation.tar.bz2" -C "models"
    if exist "models\sherpa-onnx-pyannote-segmentation-3-0\model.onnx" (
      copy /Y "models\sherpa-onnx-pyannote-segmentation-3-0\model.onnx" ^
              "models\segmentation-3.0.onnx" >nul
      rmdir /S /Q "models\sherpa-onnx-pyannote-segmentation-3-0"
      del /Q "models\_segmentation.tar.bz2"
      echo   [ ok ] Speaker segmentation model
    ) else (
      echo   [FAIL] Speaker segmentation model - archive did not contain model.onnx
      set "FAILED=1"
    )
  )
)

rem ---------------------------------------------------------------------------
rem  Inference binaries, one folder per backend.
rem
rem  Every backend is downloaded, not just the one this machine needs: the
rem  folder is meant to be copied to a different computer, and picking the
rem  wrong set at download time would only be discovered over there. Together
rem  they add about 1.1 GB against 29 GB of models, which is not worth a
rem  choice the user could get wrong.
rem
rem  whisper-vulkan is the odd one out. whisper.cpp publishes no Vulkan binary
rem  for Windows at all, so that one is built from source -- the recipe is in
rem  BUILD_NOTES.md section 9o -- and hosted on this project's own releases so
rem  nobody has to install a C++ toolchain to get it. Without it a machine with
rem  no NVIDIA card still works, but transcription drops to the CPU build and
rem  costs roughly 5-10x on that stage.
rem ---------------------------------------------------------------------------

rem  The Python runtime and ffmpeg. Neither is in the repository and neither
rem  came from anywhere until now -- a fresh clone had no way to obtain them,
rem  which made a first install impossible. The runtime is this project's own
rem  assembled environment (exact CPython + exact wheel versions, no pip at
rem  install time); ffmpeg comes from upstream, pinned to a dated build.
rem
rem  The LGPL ffmpeg is chosen deliberately over the GPL one. It decodes
rem  everything the app accepts and still has libmp3lame for the speaker
rem  clips, and it keeps the distributed folder far simpler to pass on.

call :getzip "runtime" "runtime\python.exe" 80000000 ^
  "https://github.com/NGJHD/Meeting-Summarizer/releases/download/runtime-cpython-3.12.14/runtime-cpython.zip" ^
  "Python runtime - 89 MB"

call :getffmpeg

rem  b13083 is the first tested build that runs Qwen4 (b13077 added it). The
rem  CUDA 12.4 asset rather than 13.5: it shares the CUDA 12 runtime below with
rem  whisper and asks nothing new of the display driver. On a card newer than
rem  CUDA 12.4 the driver compiles its kernels once, about three minutes on the
rem  first job, and caches them.
set "LLAMA_BUILD=b13083"
set "LLAMA_MIN_BUILD=13077"
set "WHISPER_BUILD=b4938"
set "GH=https://github.com/ggml-org"

call :getbin "llama-cuda"   90000000  ^
  "%GH%/llama.cpp/releases/download/%LLAMA_BUILD%/llama-%LLAMA_BUILD%-bin-win-cuda-12.4-x64.zip" ^
  "llama.cpp for NVIDIA - 254 MB"

call :getbin "llama-vulkan" 20000000  ^
  "%GH%/llama.cpp/releases/download/%LLAMA_BUILD%/llama-%LLAMA_BUILD%-bin-win-vulkan-x64.zip" ^
  "llama.cpp for AMD and Intel - 36 MB"

call :getbin "llama-cpu"    10000000  ^
  "%GH%/llama.cpp/releases/download/%LLAMA_BUILD%/llama-%LLAMA_BUILD%-bin-win-cpu-x64.zip" ^
  "llama.cpp without a GPU - 18 MB"

call :getbin "whisper-cuda" 300000000 ^
  "%GH%/whisper.cpp/releases/download/%WHISPER_BUILD%/whisper-cublas-12.4.0-bin-x64.zip" ^
  "whisper.cpp for NVIDIA - 671 MB"

call :getbin "whisper-cpu"  5000000   ^
  "%GH%/whisper.cpp/releases/download/%WHISPER_BUILD%/whisper-bin-x64.zip" ^
  "whisper.cpp without a GPU - 8 MB"

call :getbin "whisper-vulkan" 15000000 ^
  "https://github.com/NGJHD/Meeting-Summarizer/releases/download/whisper-vulkan-b4938/whisper-vulkan-b4938.zip" ^
  "whisper.cpp for AMD and Intel - 18 MB"

rem  The CUDA runtime is shared by both NVIDIA builds and sits in bin\ itself,
rem  where Windows finds it on PATH for either engine.
call :getbin "" 380000000 ^
  "%GH%/llama.cpp/releases/download/%LLAMA_BUILD%/cudart-llama-bin-win-cuda-12.4-x64.zip" ^
  "NVIDIA CUDA runtime - 391 MB"

echo.
echo   ---------------------------------------
if defined FAILED (
  echo   SOME DOWNLOADS FAILED. Re-run this script; finished files are skipped.
) else (
  echo   All models and binaries downloaded.
  echo.
  echo   You can now copy this entire folder to the offline machine
  echo   and start it with run.bat.
)
echo.
pause
exit /b 0

rem ---------------------------------------------------------------------------
:getzip
rem  %1 destination folder  %2 sentinel file  %3 minimum bytes  %4 url  %5 description
set "DEST=%~1"
set "SENTINEL=%~2"
set "MINSIZE=%~3"
set "URL=%~4"
set "DESC=%~5"

if exist "%SENTINEL%" (
  echo   [skip] %DESC% - already present
  exit /b 0
)
echo   [....] %DESC%
if not exist "temp" mkdir "temp"
curl.exe -L --fail --retry 5 --retry-delay 5 -C - -# -o "temp\_pkg.zip" "%URL%"
if errorlevel 1 (
  echo   [FAIL] %DESC%
  set "FAILED=1"
  exit /b 1
)
for %%A in ("temp\_pkg.zip") do set "SIZE=%%~zA"
if !SIZE! LSS %MINSIZE% (
  echo   [FAIL] %DESC% - file is smaller than expected
  set "FAILED=1"
  del /Q "temp\_pkg.zip"
  exit /b 1
)
if not exist "%DEST%" mkdir "%DEST%"
"%SystemRoot%\System32\tar.exe" -xf "temp\_pkg.zip" -C "%DEST%"
if errorlevel 1 (
  echo   [FAIL] %DESC% - could not unpack
  set "FAILED=1"
  del /Q "temp\_pkg.zip"
  exit /b 1
)
del /Q "temp\_pkg.zip"
echo   [ ok ] %DESC%
exit /b 0

rem ---------------------------------------------------------------------------
:getffmpeg
rem  Only ffmpeg.exe is kept; the archive also carries ffplay and ffprobe,
rem  which this app never calls.
if exist "bin\ffmpeg.exe" (
  echo   [skip] ffmpeg - already present
  exit /b 0
)
echo   [....] ffmpeg, LGPL build - 147 MB
if not exist "temp" mkdir "temp"
set "FFTAG=autobuild-2026-09-07-15-39"
set "FFNAME=ffmpeg-n9.0.1-27-g9b0578816c-win64-lgpl-9.0"
curl.exe -L --fail --retry 5 --retry-delay 5 -C - -# -o "temp\_ff.zip" ^
  "https://github.com/BtbN/FFmpeg-Builds/releases/download/%FFTAG%/%FFNAME%.zip"
if errorlevel 1 (
  echo   [FAIL] ffmpeg
  set "FAILED=1"
  exit /b 1
)
"%SystemRoot%\System32\tar.exe" -xf "temp\_ff.zip" -C "temp" "%FFNAME%/bin/ffmpeg.exe"
if not exist "temp\%FFNAME%\bin\ffmpeg.exe" (
  echo   [FAIL] ffmpeg - archive did not contain ffmpeg.exe
  set "FAILED=1"
  del /Q "temp\_ff.zip"
  exit /b 1
)
if not exist "bin" mkdir "bin"
move /Y "temp\%FFNAME%\bin\ffmpeg.exe" "bin\ffmpeg.exe" >nul
rmdir /S /Q "temp\%FFNAME%" 2>nul
del /Q "temp\_ff.zip"
echo   [ ok ] ffmpeg, LGPL build - 147 MB
exit /b 0

rem ---------------------------------------------------------------------------
:getbin
rem  %1 folder under bin\ - blank means bin\ itself   %2 minimum bytes
rem  %3 url   %4 description
set "SUB=%~1"
set "MINSIZE=%~2"
set "URL=%~3"
set "DESC=%~4"
if "%SUB%"=="" ( set "DEST=bin" ) else ( set "DEST=bin\%SUB%" )

if exist "%DEST%\llama-server.exe" (
  rem  An older llama.cpp cannot load the current model: replace it rather
  rem  than skip it. The build number is the one llama-server reports.
  set "HAVE_BUILD=0"
  for /f "tokens=2 delims=(," %%V in ('call "%DEST%\llama-server.exe" --version 2^>^&1 ^| findstr /c:"build "') do (
    for /f "tokens=2" %%N in ("%%V") do set "HAVE_BUILD=%%N"
  )
  if !HAVE_BUILD! GEQ %LLAMA_MIN_BUILD% goto :binskip
  echo   [....] Replacing llama.cpp build !HAVE_BUILD! in %DEST%
  rmdir /S /Q "%DEST%"
)
if exist "%DEST%\whisper-cli.exe"  goto :binskip
if "%SUB%"=="" if exist "bin\cudart64_12.dll" goto :binskip

echo   [....] %DESC%
if not exist "temp" mkdir "temp"
curl.exe -L --fail --retry 5 --retry-delay 5 -C - -# -o "temp\_bin.zip" "%URL%"
if errorlevel 1 (
  echo   [FAIL] %DESC%
  set "FAILED=1"
  exit /b 1
)
for %%A in ("temp\_bin.zip") do set "SIZE=%%~zA"
if !SIZE! LSS %MINSIZE% (
  echo   [FAIL] %DESC% - file is smaller than expected
  set "FAILED=1"
  del /Q "temp\_bin.zip"
  exit /b 1
)

if not exist "%DEST%" mkdir "%DEST%"
rem  bsdtar ships with Windows and reads zip. The absolute System32 path is
rem  deliberate: a `tar` on PATH may be GNU tar, which cannot.
"%SystemRoot%\System32\tar.exe" -xf "temp\_bin.zip" -C "%DEST%"
if errorlevel 1 (
  echo   [FAIL] %DESC% - could not unpack
  set "FAILED=1"
  del /Q "temp\_bin.zip"
  exit /b 1
)
del /Q "temp\_bin.zip"

rem  The whisper zips wrap everything in Release\; flatten it so every backend
rem  folder has the same shape.
if exist "%DEST%\Release\whisper-cli.exe" (
  move /Y "%DEST%\Release\*" "%DEST%\" >nul 2>&1
  rmdir /S /Q "%DEST%\Release" 2>nul
)
echo   [ ok ] %DESC%
exit /b 0

:binskip
echo   [skip] %DESC% - already present
exit /b 0

rem ---------------------------------------------------------------------------
:get_optional
rem  %1 target  %2 minimum bytes  %3 url  %4 description
rem
rem  As :get, but a failure is not an install failure. Used for models the app
rem  runs without: word alignment falls back to whisper's own timings, so a
rem  missing file costs some quality and nothing else. Marking FAILED here
rem  would tell the user their install is broken when it is not.
rem  Remember whether anything had already failed: clearing FAILED
rem  unconditionally would erase an earlier, real failure.
set "WASFAILED=%FAILED%"
call :get %1 %2 %3 %4
if errorlevel 1 (
  set "FAILED=%WASFAILED%"
  echo   [skip] %~4 - optional, continuing without it
)
exit /b 0

:get
rem  %1 target  %2 minimum bytes  %3 url  %4 description
rem  NOTE: the description must not contain ( or ) -- it is echoed inside
rem  a parenthesised if-block, and cmd would treat them as block delimiters.
set "TARGET=%~1"
set "MINSIZE=%~2"
set "URL=%~3"
set "DESC=%~4"

if exist "%TARGET%" (
  for %%A in ("%TARGET%") do set "SIZE=%%~zA"
  if !SIZE! GEQ %MINSIZE% (
    echo   [skip] %DESC% - already present
    exit /b 0
  )
  echo   [redo] %DESC% - previous file was incomplete
  del /Q "%TARGET%"
)

echo   [....] %DESC%
rem  -C - resumes a partial download rather than starting over.
curl.exe -L --fail --retry 5 --retry-delay 5 -C - -# -o "%TARGET%" "%URL%"
if errorlevel 1 (
  echo   [FAIL] %DESC%
  set "FAILED=1"
  exit /b 1
)

for %%A in ("%TARGET%") do set "SIZE=%%~zA"
if !SIZE! LSS %MINSIZE% (
  echo   [FAIL] %DESC% - file is smaller than expected ^(!SIZE! bytes^)
  set "FAILED=1"
  exit /b 1
)
echo   [ ok ] %DESC%
exit /b 0
