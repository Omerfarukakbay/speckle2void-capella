@echo off
REM Activation script for Speckle2Void training environment
REM Run this script before training: .\activate_env.bat

echo ========================================
echo Activating Speckle2Void Environment
echo ========================================
echo.

call conda activate speckle2void

echo.
echo Environment activated!
echo Python version:
python --version
echo.
echo To train the model, run:
echo   python train_capella_model.py
echo.
echo To deactivate when done:
echo   conda deactivate
echo.
