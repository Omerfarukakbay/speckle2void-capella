#!/usr/bin/env python
# coding: utf-8
"""
Script to prepare Capella SAR data for Speckle2Void training
Converts TIF intensity images to .mat format compatible with the model
"""

import os
import numpy as np
import tifffile
import scipy.io as sio
from glob import glob
import argparse

def create_complex_from_intensity(intensity_data):
    """
    Create synthetic complex data from intensity images
    Since Capella GEO products are intensity-only, we create synthetic complex data
    by taking sqrt (to get amplitude) and adding random phase
    
    Note: This is a workaround since we don't have SLC data.
    Ideally, SLC products should be used for proper decorrelation.
    """
    # Convert intensity to amplitude
    amplitude = np.sqrt(intensity_data.astype(np.float32))
    
    # Generate random phase (uniform distribution from -pi to pi)
    phase = np.random.uniform(-np.pi, np.pi, amplitude.shape)
    
    # Create complex data
    complex_data = amplitude * np.exp(1j * phase)
    
    return complex_data

def split_into_chunks(image, max_size=10000):
    """
    Split large images into smaller chunks of max_size x max_size
    """
    h, w = image.shape
    chunks = []
    
    # Calculate number of chunks needed
    n_rows = int(np.ceil(h / max_size))
    n_cols = int(np.ceil(w / max_size))
    
    for i in range(n_rows):
        for j in range(n_cols):
            # Calculate chunk boundaries
            row_start = i * max_size
            row_end = min((i + 1) * max_size, h)
            col_start = j * max_size
            col_end = min((j + 1) * max_size, w)
            
            chunk = image[row_start:row_end, col_start:col_end]
            
            # Only add chunks that are reasonably sized (at least 1000x1000)
            if chunk.shape[0] >= 1000 and chunk.shape[1] >= 1000:
                chunks.append(chunk)
    
    return chunks

def process_capella_tif(tif_file, output_dir, max_size=10000, create_complex=True):
    """
    Process a single Capella TIF file and save as .mat format
    
    Parameters:
    -----------
    tif_file : str
        Path to input TIF file
    output_dir : str
        Directory to save output .mat files
    max_size : int
        Maximum size for each dimension (will split if larger)
    create_complex : bool
        Whether to create synthetic complex data from intensity
    """
    print(f"Processing {os.path.basename(tif_file)}...")
    
    # Read the TIF file
    img = tifffile.imread(tif_file)
    print(f"  Original shape: {img.shape}, dtype: {img.dtype}")
    
    # Convert to float32 intensity
    img = img.astype(np.float32)
    
    # Split into chunks if needed
    if img.shape[0] > max_size or img.shape[1] > max_size:
        chunks = split_into_chunks(img, max_size)
        print(f"  Split into {len(chunks)} chunks")
    else:
        chunks = [img]
    
    # Process each chunk
    base_name = os.path.splitext(os.path.basename(tif_file))[0]
    
    for idx, chunk in enumerate(chunks):
        if create_complex:
            # Create synthetic complex data
            cout = create_complex_from_intensity(chunk)
            print(f"  Chunk {idx}: Created complex data with shape {cout.shape}")
        else:
            # Use intensity directly (not recommended for Speckle2Void)
            cout = chunk
        
        # Create output filename
        if len(chunks) > 1:
            output_file = os.path.join(output_dir, f"decorr_complex_{base_name}_chunk{idx}.mat")
        else:
            output_file = os.path.join(output_dir, f"decorr_complex_{base_name}.mat")
        
        # Save as .mat file with 'cout' variable (expected by Speckle2Void)
        sio.savemat(output_file, {'cout': cout}, do_compression=True)
        print(f"  Saved: {output_file}")

def main():
    parser = argparse.ArgumentParser(description='Prepare Capella data for Speckle2Void')
    parser.add_argument('--input_dir', type=str, default='.',
                        help='Directory containing Capella TIF files')
    parser.add_argument('--train_dir', type=str, default='data_train',
                        help='Output directory for training data')
    parser.add_argument('--test_dir', type=str, default='data_test',
                        help='Output directory for test data')
    parser.add_argument('--test_split', type=float, default=0.15,
                        help='Fraction of files to use for testing (default: 0.15)')
    parser.add_argument('--max_size', type=int, default=10000,
                        help='Maximum size for each dimension')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for train/test split')
    
    args = parser.parse_args()
    
    # Set random seed
    np.random.seed(args.seed)
    
    # Create output directories
    os.makedirs(args.train_dir, exist_ok=True)
    os.makedirs(args.test_dir, exist_ok=True)
    
    # Find all Capella TIF files
    tif_files = glob(os.path.join(args.input_dir, 'CAPELLA*.tif'))
    tif_files.sort()
    
    if len(tif_files) == 0:
        print(f"No Capella TIF files found in {args.input_dir}")
        return
    
    print(f"Found {len(tif_files)} Capella TIF files")
    
    # Randomly split into train and test
    np.random.shuffle(tif_files)
    n_test = max(1, int(len(tif_files) * args.test_split))
    test_files = tif_files[:n_test]
    train_files = tif_files[n_test:]
    
    print(f"\nTraining files: {len(train_files)}")
    print(f"Test files: {len(test_files)}")
    
    # Process training files
    print("\n=== Processing Training Data ===")
    for tif_file in train_files:
        process_capella_tif(tif_file, args.train_dir, max_size=args.max_size)
    
    # Process test files
    print("\n=== Processing Test Data ===")
    for tif_file in test_files:
        process_capella_tif(tif_file, args.test_dir, max_size=args.max_size)
    
    print("\n=== Data Preparation Complete ===")
    print(f"Training data saved to: {args.train_dir}")
    print(f"Test data saved to: {args.test_dir}")
    print("\nNOTE: Since Capella GEO products are intensity-only (not SLC),")
    print("synthetic complex data was created. For best results, use SLC products")
    print("and apply the MATLAB decorrelation scripts provided in the repository.")

if __name__ == '__main__':
    main()
