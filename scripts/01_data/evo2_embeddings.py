"""Evo 2 embeddings of the mitogenomes (step 1 of 2).

Saves layer blocks.28.mlp.l3 of evo2_7b for every sequence in a FASTA file as
embeddings/<sequence id>.pt, shape (1, sequence length, 4096). evo2_pooling.py
averages these into one vector per mitogenome.

Requires a CUDA GPU, PyTorch, evo2 (https://github.com/ArcInstitute/evo2),
Biopython and tqdm. Run from the folder that holds mitogenomes.fasta.
"""

import torch
from evo2 import Evo2
from Bio import SeqIO
from tqdm import tqdm
import os

# Configuration
FASTA_FILE = 'mitogenomes.fasta'
OUTPUT_DIR = 'embeddings'
LAYER_NAME = 'blocks.28.mlp.l3'
MODEL_NAME = 'evo2_7b'

# Create the output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Initialize the model
print(f"Loading {MODEL_NAME} model...")
evo2_model = Evo2(MODEL_NAME)
print("Model loaded successfully.")

# Count the total number of records for tqdm
print(f"Counting sequences in {FASTA_FILE}...")
num_records = sum(1 for _ in SeqIO.parse(FASTA_FILE, "fasta"))
print(f"Found {num_records} sequences.")

# Process the FASTA file
print("Processing sequences and generating embeddings...")

with open(FASTA_FILE, "r") as handle:
    for record in tqdm(SeqIO.parse(handle, "fasta"), total=num_records, desc="Generating Embeddings"):
        sequence_id = record.id
        sequence = str(record.seq)

        # Tokenize the sequence and move it to the GPU if there is one
        input_ids = torch.tensor(
            evo2_model.tokenizer.tokenize(sequence),
            dtype=torch.int,
        ).unsqueeze(0).to('cuda:0' if torch.cuda.is_available() else 'cpu')

        # Forward pass without gradients, keeping only the chosen layer
        with torch.no_grad():
            _, embeddings = evo2_model(input_ids, return_embeddings=True, layer_names=[LAYER_NAME])
        embedding_tensor = embeddings[LAYER_NAME]

        # One .pt file per sequence
        output_filename = os.path.join(OUTPUT_DIR, f"{sequence_id}.pt")
        torch.save(embedding_tensor, output_filename)

print("\nProcessing complete.")
print(f"Embeddings saved to the '{OUTPUT_DIR}' directory.")
