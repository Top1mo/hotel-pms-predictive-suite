@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist "src\regression\random_forest.py" (
  echo This launcher belongs in the project folder beside main.py.
  echo For Desktop access, create a shortcut to the original file.
  goto failed
)
set "PY=.venv\rf\Scripts\python.exe"
if exist "%PY%" goto deps
set "BASE=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if exist "%BASE%" (
  "%BASE%" -m venv .venv\rf || goto failed
) else (
  py -3 -m venv .venv\rf || goto failed
)
:deps
"%PY%" -m pip install --disable-pip-version-check --only-binary=:all: "numpy>=1.26,<3" "pandas>=2.2,<3" "scikit-learn>=1.5,<1.8" pyyaml joblib pytest || goto failed
"%PY%" -m pytest -q tests/test_random_forest.py --basetemp=".venv\pytest-%RANDOM%-%RANDOM%" || goto failed
"%PY%" src/data/download.py || goto failed
if not exist data\splits\train.csv goto prepare
if not exist data\splits\validation.csv goto prepare
goto train
:prepare
"%PY%" main.py prepare || goto failed
:train
"%PY%" -u -m src.regression.random_forest --jobs 4 || goto failed
echo Results are in outputs\regression\random_forest\validation.csv
pause
exit /b 0
:failed
echo Training stopped. Read the error above.
pause
exit /b 1
