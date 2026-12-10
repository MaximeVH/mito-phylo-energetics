"""Average the Evo 2 embeddings over positions (step 2 of 2).

Turns each <accession>.pt from evo2_embeddings.py into a 4096-long vector,
<accession>.npy. Together these form all_reduced_evo2_embeddings.csv in the
large-data archive. Set EMBEDDINGS_DIR and OUTPUT_DIR to your own run.
Requires PyTorch and NumPy.
"""

import torch
import numpy as np
import os
from pathlib import Path

# Configuration
EMBEDDINGS_DIR = '/mnt/main/additional_AmP_mitos2025_embeddings'
OUTPUT_DIR = 'reduced_embeddings_additional'

def perform_global_average_pooling(input_dir: str, output_dir: str):
    """
    Loads all PyTorch embedding files, performs Global Average Pooling (GAP)
    along the sequence dimension, and saves the resulting fixed-length vectors
    as NumPy arrays (.npy) to the output directory.
    """

    input_path = Path(input_dir)
    output_path = Path(output_dir)

    # 1. Create the output directory if it doesn't exist
    print(f"Ensuring output directory '{output_dir}/' exists...")
    try:
        output_path.mkdir(exist_ok=True)
        print("Directory ready.")
    except Exception as e:
        print(f"Error creating output directory: {e}")
        return

    # 2. Find all .pt files
    embedding_files = list(input_path.glob('*.pt'))
    total_files = len(embedding_files)

    if total_files == 0:
        print(f"Error: No .pt files found in the directory '{input_dir}/'.")
        return

    print(f"\nFound {total_files} embedding files. Starting pooling process...")

    successful_count = 0

    for i, file_path in enumerate(embedding_files):
        try:
            # 3. Load the tensor (it may load onto the GPU if one is available)
            embedding_tensor = torch.load(file_path, weights_only=False)

            # Convert BFloat16 to Float32, which NumPy can handle
            if embedding_tensor.dtype == torch.bfloat16:
                embedding_tensor = embedding_tensor.to(torch.float32)

            # Expected shape is (1, L_i, 4096), where L_i is variable
            if embedding_tensor.ndim != 3:
                print(f"Skipping {file_path.name}: Expected 3 dimensions, got {embedding_tensor.ndim}.")
                continue

            # 4. Global average pooling over the sequence length (dim=1)
            pooled_tensor = torch.mean(embedding_tensor, dim=1)
            # pooled_tensor shape is now (1, 4096)

            # 5. Convert to a NumPy array on the CPU, shape (4096,)
            pooled_numpy = pooled_tensor.cpu().squeeze().numpy()

            # 6. Save as <accession>.npy
            output_file_name = file_path.stem + '.npy'
            output_file_path = output_path / output_file_name

            np.save(output_file_path, pooled_numpy)
            successful_count += 1

            print(f"Processed {i+1}/{total_files}: {file_path.name} -> {output_file_name}")

        except Exception as e:
            print(f"--- ERROR processing {file_path.name}: {e}")

    print(f"\n--- Processing Complete ---")
    print(f"Successfully processed and saved {successful_count} fixed-length embeddings to '{output_dir}/'.")
    print(f"The resulting arrays all have a shape of (4096,).")


if __name__ == "__main__":
    perform_global_average_pooling(EMBEDDINGS_DIR, OUTPUT_DIR)
