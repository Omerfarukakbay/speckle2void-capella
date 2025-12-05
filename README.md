# Speckle2Void Training for Capella SAR Data

This repository contains code for training the Speckle2Void model on Capella SAR imagery.

## Files

- `Speckle2Void_Training_Capella.ipynb` - Main training notebook for Google Colab
- `prepare_capella_data.py` - Script to convert Capella TIF images to .mat format
- `train_capella_model.py` - Standalone training script
- `capella_patch.py` - Model patch for Capella data
- `activate_env.bat` - Script to activate conda environment

## Quick Start with Google Colab

1. **Upload your data to Google Drive:**
   - Place training .mat files in `MyDrive/data_train/`
   - Place test .mat files in `MyDrive/data_test/`

2. **Open the notebook in Colab:**
   - Go to [Google Colab](https://colab.research.google.com)
   - File → Open notebook → GitHub
   - Enter your repository URL
   - Open `Speckle2Void_Training_Capella.ipynb`

3. **Enable GPU:**
   - Runtime → Change runtime type → GPU (T4 or better)

4. **Run all cells** and the notebook will:
   - Mount Google Drive
   - Clone speckle2void repository
   - Load your data from Drive
   - Train the model with GPU
   - Save checkpoints back to Drive

## Training Time

- With Colab GPU (T4): ~6-8 hours for 150 epochs
- Checkpoints saved every 5000 steps

## Requirements

The notebook automatically installs required packages in Colab. For local training, see `requirements_updated.txt`.

## Data Format

Training expects decorrelated complex SAR data in .mat format with variable name `cout`. Use `prepare_capella_data.py` to convert TIF images.

## Original Repository

Based on [diegovalsesia/speckle2void](https://github.com/diegovalsesia/speckle2void)
