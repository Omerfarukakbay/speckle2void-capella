# Speckle2Void Training Guide for Capella Data

## Summary

I've analyzed the Speckle2Void model and prepared your Capella SAR data for training. Here's what has been completed and what you need to do next.

## What Was Done

### 1. ✅ Data Preparation (COMPLETED)
- **Analyzed Capella TIF files**: Found 10 Capella GEO (geocoded intensity) images
- **Converted to .mat format**: Created 68 training files and 15 test files
- **Data split**: 80% training (8 images), 20% testing (2 images)
- **Locations**: 
  - Training data: `data_train/` (68 .mat files)
  - Test data: `data_test/` (15 .mat files)

### 2. ✅ Scripts Created (COMPLETED)
- **`prepare_capella_data.py`**: Converts TIF to .mat format with synthetic complex data
- **`train_capella_model.py`**: Modified training script for Capella data
- **`capella_patch.py`**: Patches the Speckle2Void model to handle test data correctly

## How Speckle2Void Works

### Model Architecture
- **Self-supervised Bayesian despeckling**: Learns directly from noisy SAR images without clean references
- **Blind-spot network**: Uses a special receptive field that excludes the center pixel
- **Architecture**: 
  - 4 directional sub-networks (rotated 0°, 90°, 180°, 270°)
  - 15 convolutional layers + batch normalization per sub-network
  - Combines outputs to predict alpha and beta parameters of posterior distribution
  - Outputs: denoised image via posterior mean estimation

### Training Process
1. **Input**: Noisy SAR intensity patches (64x64 pixels)
2. **Network predicts**: Alpha and beta parameters for each pixel
3. **Loss function**: Negative log-likelihood + total variation regularization
4. **Output**: Denoised SAR image

### Key Parameters
- **L_noise**: Assumes speckle follows Gamma(L, L) distribution (L=1 for single-look intensity)
- **clip**: Threshold to detect/preserve point targets (500000)
- **norm**: Normalization factor (100000)
- **shift_list**: Variable blind-spot shifts [3, 1]

## Important Note About Data

⚠️ **Your Capella images are geocoded (GEO) intensity products, NOT SLC (Single Look Complex).**

The original Speckle2Void paper requires:
1. **SLC complex data** (In-phase + Quadrature components)
2. **Speckle decorrelation** preprocessing (MATLAB scripts provided)

Since you have only intensity data, I created **synthetic complex data** by:
- Taking sqrt of intensity (to get amplitude)
- Adding random phase uniformly distributed [-π, π]

This workaround allows training but **may not achieve optimal results**. For best performance, you should obtain Capella SLC products.

## Environment Issues

⚠️ **TensorFlow 1.14-1.15 compatibility problem**

The original code requires TensorFlow 1.14/1.15 which has compatibility issues with:
- Python 3.12 (your current version)
- Modern NumPy versions
- Windows build tools

### Solution Options

**Option 1: Use Conda with Python 3.7** (RECOMMENDED)
```bash
# Create new conda environment
conda create -n speckle2void python=3.7
conda activate speckle2void

# Install dependencies
cd speckle2void
pip install tensorflow==1.15.5
pip install keras==2.3.1
pip install numpy==1.16.6 scipy==1.3.0
pip install matplotlib jupyter tifffile scikit-image pillow h5py tqdm termcolor
```

**Option 2: Use TensorFlow 2.x** (REQUIRES CODE MODIFICATIONS)
The code needs significant updates to work with TensorFlow 2.x:
- Replace `tf.Session()` with `tf.function` and eager execution
- Update `tf.placeholder` to `tf.Variable` or function arguments
- Replace `tf.train.AdamOptimizer` with `tf.keras.optimizers.Adam`
- Update batch normalization calls
- Migrate other TF 1.x API calls

**Option 3: Use Docker**
```dockerfile
FROM tensorflow/tensorflow:1.15.5-py3
# Add your dependencies
```

## Training Instructions

Once environment is set up:

### 1. Train the Model
```bash
cd c:\Users\omerf\OneDrive\Desktop\SAR-bitirme\specletovoid
python train_capella_model.py
```

### 2. Monitor Training
```bash
# In another terminal
tensorboard --logdir=./graphs/speckle2void_capella/
```
Then open: http://localhost:6006

### 3. Training Configuration (in train_capella_model.py)
- **Epochs**: 150 (will take several hours/days depending on GPU)
- **Batch size**: 16
- **Patch size**: 64x64
- **Steps per epoch**: 2000
- **Checkpoints**: Saved every 5000 steps to `checkpoints/speckle2void_capella/`

### 4. Expected Training Time
- **With GPU**: ~6-12 hours for 150 epochs
- **With CPU**: ~3-5 days (not recommended)

## Testing the Model

After training, use the prediction notebook:
```python
# In Python/Jupyter
import sys
sys.path.insert(0, './speckle2void')
from capella_patch import apply_capella_patch
import tensorflow as tf

Speckle2V = apply_capella_patch()
tf.reset_default_graph()

# Load trained model
model = Speckle2V(
    dir_train='./data_train',
    dir_test='./data_test',
    file_checkpoint='checkpoints/speckle2void_capella/model.ckpt-XXXXX',  # Use latest
    batch_size=1,
    patch_size=64,
    model_name='speckle2void_capella',
    lr=1e-04,
    steps_per_epoch=2000,
    k_penalty_tv=5e-05,
    shift_list=[3, 1],
    prob=[0.9, 0.1],
    clip=500000,
    norm=100000,
    L_noise=1
)

model.build()
model.test()
```

## Files Created

```
specletovoid/
├── prepare_capella_data.py          # Data conversion script
├── train_capella_model.py           # Training script
├── capella_patch.py                 # Model patch for test data
├── requirements_updated.txt         # Updated dependencies
├── data_train/                      # 68 training .mat files
├── data_test/                       # 15 test .mat files
└── speckle2void/                    # Original repository
    ├── Speckle2Void.py
    ├── libraries/
    │   ├── DataGenerator.py
    │   ├── DataWrapper.py
    │   └── utils.py
    └── Decorrelation/               # MATLAB decorrelation scripts
```

## Next Steps

1. **Set up Python 3.7 environment** with conda (Option 1 above)
2. **Install TensorFlow 1.15** and dependencies
3. **Run training**: `python train_capella_model.py`
4. **Monitor progress** with TensorBoard
5. **Test the model** on validation data after training

## Recommendations

1. **Consider obtaining Capella SLC products** for better results
2. **If you have MATLAB**, apply the decorrelation scripts:
   - Convert TIF → Complex MAT (with real IQ data)
   - Run `Decorrelation/decorrelate.m`
   - Use decorrelated data for training
3. **Start with fewer epochs** (e.g., 30) to verify everything works
4. **Use GPU** if available for reasonable training times

## References

- Original paper: [Speckle2Void: Deep Self-Supervised SAR Despeckling](https://arxiv.org/abs/2007.02075)
- GitHub: https://github.com/diegovalsesia/speckle2void
- Capella documentation: https://www.capellaspace.com/

## Questions?

The model is ready to train once you set up the correct Python environment. The main blocker is the TensorFlow 1.15 compatibility with your current Python 3.12 installation.
