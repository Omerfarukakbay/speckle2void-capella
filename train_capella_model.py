#!/usr/bin/env python
# coding: utf-8
"""
Training script for Speckle2Void with Capella SAR data
Adapted from the original training notebook
"""

import os
import sys

# Add the speckle2void library path
sys.path.insert(0, './speckle2void')
sys.path.insert(0, './speckle2void/libraries')

# GPU configuration (comment out if not using GPU or adjust device number)
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # Use GPU 0, or "-1" for CPU only

import tensorflow as tf

# Apply Capella data patch
from capella_patch import apply_capella_patch
Speckle2V = apply_capella_patch()

print("=" * 70)
print("Speckle2Void Training Script for Capella Data")
print("=" * 70)

# Check TensorFlow version
print(f"\nTensorFlow version: {tf.__version__}")

# Check if GPU is available
if tf.test.is_gpu_available():
    print("GPU is available!")
    print(f"GPU devices: {tf.test.gpu_device_name()}")
else:
    print("No GPU found. Training will use CPU (this will be slower).")

print("\n" + "=" * 70)

# Reset default graph
tf.reset_default_graph()

# Training Configuration
config = {
    'dir_train': './data_train',           # Directory with training .mat files
    'dir_test': './data_test',              # Directory with test .mat files
    'file_checkpoint': None,                # None = start fresh, or path to checkpoint
    'batch_size': 16,                       # Batch size for training
    'patch_size': 64,                       # Size of training patches
    'model_name': 'speckle2void_capella',  # Model name for checkpoints
    'lr': 1e-04,                           # Learning rate
    'steps_per_epoch': 2000,               # Steps per epoch
    'k_penalty_tv': 5e-05,                 # Total variation penalty coefficient
    'shift_list': [3, 1],                  # List of possible shifts
    'prob': [0.9, 0.1],                    # Probabilities for each shift
    'clip': 500000,                        # Clipping threshold for high values
    'norm': 100000,                        # Normalization factor
    'L_noise': 1,                          # Noise parameter (gamma distribution)
    'n_epochs': 150,                       # Number of epochs to train
}

print("\nTraining Configuration:")
print("-" * 70)
for key, value in config.items():
    print(f"{key:20s}: {value}")
print("-" * 70)

# Verify data directories exist
if not os.path.exists(config['dir_train']):
    raise ValueError(f"Training directory not found: {config['dir_train']}")
if not os.path.exists(config['dir_test']):
    raise ValueError(f"Test directory not found: {config['dir_test']}")

# Count available training and test files
train_files = [f for f in os.listdir(config['dir_train']) if f.endswith('.mat')]
test_files = [f for f in os.listdir(config['dir_test']) if f.endswith('.mat')]

print(f"\nFound {len(train_files)} training files")
print(f"Found {len(test_files)} test files")

if len(train_files) == 0:
    raise ValueError("No training files found! Please run prepare_capella_data.py first.")
if len(test_files) == 0:
    raise ValueError("No test files found! Please run prepare_capella_data.py first.")

print("\n" + "=" * 70)
print("Initializing Speckle2Void Model...")
print("=" * 70 + "\n")

# Instantiate the model
model = Speckle2V(
    dir_train=config['dir_train'],
    dir_test=config['dir_test'],
    file_checkpoint=config['file_checkpoint'],
    batch_size=config['batch_size'],
    patch_size=config['patch_size'],
    model_name=config['model_name'],
    lr=config['lr'],
    steps_per_epoch=config['steps_per_epoch'],
    k_penalty_tv=config['k_penalty_tv'],
    shift_list=config['shift_list'],
    prob=config['prob'],
    clip=config['clip'],
    norm=config['norm'],
    L_noise=config['L_noise']
)

print("Building computation graph...")
model.build()

print("\n" + "=" * 70)
print("Starting Training...")
print("=" * 70)
print("\nTraining will run for {} epochs".format(config['n_epochs']))
print("Checkpoints will be saved every 5000 steps to: checkpoints/{}/".format(config['model_name']))
print("TensorBoard logs will be saved to: graphs/{}/".format(config['model_name']))
print("\nTo monitor training with TensorBoard, run in another terminal:")
print("  tensorboard --logdir=./graphs/{}/".format(config['model_name']))
print("\n" + "=" * 70 + "\n")

try:
    # Train the model
    final_step = model.train(n_epochs=config['n_epochs'])
    
    print("\n" + "=" * 70)
    print("Training Completed!")
    print("=" * 70)
    print(f"Final step: {final_step}")
    print(f"Model checkpoints saved in: checkpoints/{config['model_name']}/")
    print(f"TensorBoard logs saved in: graphs/{config['model_name']}/")
    print("\n" + "=" * 70)
    
except KeyboardInterrupt:
    print("\n\nTraining interrupted by user!")
    print("Latest checkpoint has been saved.")
    
except Exception as e:
    print(f"\n\nError during training: {e}")
    import traceback
    traceback.print_exc()
    raise

print("\nTo test the trained model, run the prediction script.")
