#!/usr/bin/env python
# coding: utf-8
"""
Modified Speckle2Void class to handle Capella test data
This patches the test data loading to work with our converted Capella files
"""

import os
import sys
sys.path.insert(0, './speckle2void/libraries')

import numpy as np

# Monkey-patch the get_data method to handle Capella test files
def patched_get_data(self):
    """
    Modified get_data method that handles Capella test files
    """
    from DataGenerator import DataGenerator
    from DataWrapper import DataWrapper
    from keras.engine.training_utils import iter_sequence_infinite
    
    with tf.name_scope('data'):
        
        # Training Data Preparation
        datagen = DataGenerator()
        imgs = datagen.load_imgs_from_directory(
            directory=self.dir_train,
            filter='decorr*.mat',
            max_files=None
        )
        
        # Extracting overlapping training patches 256x256 
        images = datagen.generate_patches_from_list(
            imgs, 
            shape=(256, 256),
            num_patches_per_img=2000,
            augment=False
        )
        
        np.random.shuffle(images)
        
        X_train_noisy = images
        
        # TRAINING
        # Compute mask for training images to exclude them in the loss computation
        indexes = np.where(X_train_noisy > self.clip)
        self.mask_train = np.ones_like(X_train_noisy, dtype=np.bool)
        self.mask_train[indexes] = False
        
        print('Clipping...')
        # Replace high backscatters with the median
        X_train_noisy = np.clip(X_train_noisy, 0, None)
        self.X_train_noisy_clipped = X_train_noisy
        medians = np.median(X_train_noisy, axis=[1,2], keepdims=True)
        self.X_train_noisy_clipped = np.where(
            self.X_train_noisy_clipped > self.clip, 
            medians, 
            X_train_noisy
        )
        
        print('Normalizing...')
        # Normalization
        self.X_train_noisy_clipped = (self.X_train_noisy_clipped.astype(np.float32))
        self.X_train_noisy_clipped /= self.norm
        
        self.training_data_wrapper = DataWrapper(
            self.X_train_noisy_clipped,
            self.mask_train,
            self.batch_size,
            shape=(self.img_rows, self.img_cols)
        )
        
        self.training_data_iter = iter_sequence_infinite(self.training_data_wrapper)
        
        # TEST IMAGES - Modified for Capella data
        print('Loading test images...')
        images_test = datagen.load_imgs_from_directory(
            directory=self.dir_test,
            filter='decorr*.mat',
            max_files=5  # Load up to 5 test files
        )
        
        if len(images_test) == 0:
            raise ValueError(f"No test images found in {self.dir_test}")
        
        # Convert to array and extract patches for testing
        images_test_patches = []
        for img in images_test:
            # img has shape (1, H, W, 1) from load_imgs_from_directory
            img_data = img[0, :, :, 0]  # Extract 2D image
            h, w = img_data.shape
            
            # Extract several 1000x1000 patches if image is large enough
            if h >= 1000 and w >= 1000:
                # Extract up to 3 patches per image
                num_patches = min(3, (h // 1000) * (w // 1000))
                for _ in range(num_patches):
                    i = np.random.randint(0, h - 1000)
                    j = np.random.randint(0, w - 1000)
                    patch = img_data[i:i+1000, j:j+1000]
                    images_test_patches.append(patch[np.newaxis, :, :, np.newaxis])
            elif h >= 500 and w >= 500:
                # For smaller images, extract smaller patches
                patch_size = min(h, w, 1000)
                i = (h - patch_size) // 2
                j = (w - patch_size) // 2
                patch = img_data[i:i+patch_size, j:j+patch_size]
                images_test_patches.append(patch[np.newaxis, :, :, np.newaxis])
        
        if len(images_test_patches) == 0:
            raise ValueError("No suitable test patches could be extracted")
        
        # Limit to maximum 7 test patches
        images_test_patches = images_test_patches[:7]
        images_test = np.concatenate(images_test_patches, axis=0)
        
        print(f'Test images shape: {images_test.shape}')
        
        self.images_test = images_test
        
        # Compute mask for test images to be able to place the point targets back
        indexes = np.where(self.images_test > self.clip)
        self.mask_test = np.ones_like(self.images_test, dtype=np.bool)
        self.mask_test[indexes] = False
        
        # Clipping high backscattering FOR TEST
        self.images_test_clipped = np.clip(self.images_test, 0, None)
        medians = np.median(self.images_test, axis=[1,2], keepdims=True)
        self.images_test_clipped = np.where(
            self.images_test_clipped > self.clip,
            medians,
            self.images_test
        )
        
        # Normalization 
        self.images_test_clipped = (self.images_test_clipped.astype(np.float32)) / self.norm


# Import tensorflow after defining the patch
import tensorflow as tf

def apply_capella_patch():
    """
    Apply the Capella data patch to Speckle2V class
    Call this before instantiating the model
    """
    from Speckle2Void import Speckle2V
    
    # Replace the get_data method
    Speckle2V.get_data = patched_get_data
    
    print("✓ Capella data patch applied to Speckle2V")
    
    return Speckle2V
