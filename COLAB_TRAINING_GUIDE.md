# Google Colab Training Instructions for Speckle2Void

## Overview

I've created a Google Colab notebook (`Speckle2Void_Training_Capella.ipynb`) that will allow you to train the Speckle2Void model with free GPU access.

## Steps to Train on Google Colab

### 1. **Open the Notebook in VS Code**
   - The notebook file is: `Speckle2Void_Training_Capella.ipynb`
   - Open it in VS Code (it should open with Jupyter support)

### 2. **Connect to Google Colab**
   - Install the Google Colab extension in VS Code if not already installed
   - Or, alternatively, upload the notebook directly to Google Colab:
     - Go to https://colab.research.google.com
     - Click "File" → "Upload notebook"
     - Upload `Speckle2Void_Training_Capella.ipynb`

### 3. **Enable GPU in Colab**
   - In Colab: Click "Runtime" → "Change runtime type"
   - Select "GPU" (T4 or better) as hardware accelerator
   - Click "Save"

### 4. **Prepare Your Data**

You have two options:

#### Option A: Upload Directly to Colab
1. Run the first few cells to set up the environment
2. Use Colab's file browser (folder icon on left) to upload your .mat files:
   - Upload files from `data_train/` to the notebook's `data_train/` folder
   - Upload files from `data_test/` to the notebook's `data_test/` folder

#### Option B: Use Google Drive (Recommended for large datasets)
1. Zip your data folders:
   ```powershell
   # In your local terminal
   cd c:\Users\omerf\OneDrive\Desktop\SAR-bitirme\specletovoid
   Compress-Archive -Path data_train,data_test -DestinationPath capella_data.zip
   ```

2. Upload `capella_data.zip` to your Google Drive

3. In the Colab notebook, mount Google Drive and extract:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   
   !unzip /content/drive/MyDrive/capella_data.zip -d ./
   ```

### 5. **Run Training**
   - Execute cells sequentially (Shift+Enter)
   - The notebook will:
     - Install dependencies
     - Load your data
     - Build the model
     - Train with GPU acceleration
     - Save checkpoints every 5000 steps

### 6. **Monitor Training**
   - TensorBoard will be available in the notebook
   - Watch loss curves and denoised image samples
   - Training typically takes 6-12 hours for 150 epochs with GPU

### 7. **Download Results**
   - The notebook includes cells to:
     - Download checkpoint archive as ZIP
     - Save models to Google Drive
     - Visualize denoising results

## Notebook Structure

1. **Setup Environment** - Install TensorFlow and dependencies
2. **Upload Data** - Get your .mat files into Colab
3. **Apply Patch** - Modify Speckle2Void for Capella data
4. **Configure Model** - Set training parameters
5. **Train** - Run the training loop
6. **Monitor** - View TensorBoard
7. **Download** - Get trained model
8. **Test & Visualize** - See denoising results

## Advantages of Using Colab

✅ **Free GPU access** (NVIDIA T4 or better)
✅ **No local environment issues** (TensorFlow 1.15 works perfectly)
✅ **12GB+ RAM** available
✅ **Pre-installed packages** (TensorFlow, Keras, NumPy, etc.)
✅ **Persistent sessions** (can run for hours)
✅ **Easy sharing** (share notebook link with collaborators)

## Expected Training Time

- **With Colab GPU (T4)**: ~6-8 hours for 150 epochs
- **Checkpoints saved**: Every 5000 steps
- **Can interrupt and resume**: Load latest checkpoint to continue

## Important Notes

⚠️ **Colab session limits**: Free tier has ~12 hour limit, then disconnects
- Save checkpoints to Google Drive regularly
- Can resume training from checkpoints

⚠️ **Data size**: If your data is >5GB, use Google Drive method

⚠️ **Monitor progress**: Check TensorBoard to ensure model is learning

## Alternative: Run Locally with Your Virtual Environment

If you prefer to train locally, your conda environment is ready:

```powershell
# Activate environment
conda activate speckle2void

# Train locally
cd c:\Users\omerf\OneDrive\Desktop\SAR-bitirme\specletovoid
python train_capella_model.py
```

**But training on CPU will be much slower** (~3-5 days vs 6-8 hours on GPU)

## Next Steps

1. **Open the Colab notebook** in VS Code or upload to colab.research.google.com
2. **Enable GPU** in runtime settings
3. **Upload your data** (57 training files, 15 test files)
4. **Run all cells** and wait for training to complete
5. **Download the trained model** when finished

The notebook is fully self-contained and includes all necessary code!
