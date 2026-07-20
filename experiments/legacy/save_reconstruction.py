import numpy as np
import torch

from dataset import SparseMidiDataset
from model import MidiAutoencoder


DATASET_DIR = "data/processed"
MODEL_PATH = "autoencoder.pth"
OUTPUT_PATH = "reconstruction_topk_window_0000.npy"

LATENT_SIZE = 512
TOP_K = 600

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset = SparseMidiDataset(DATASET_DIR)

x = dataset[0].unsqueeze(0).to(device)

model = MidiAutoencoder(latent_size=LATENT_SIZE).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

with torch.no_grad():
    note_logits, velocity = model(x)
    presence_prob = torch.sigmoid(note_logits)

presence_prob = presence_prob[0]
velocity = velocity[0]

flat_probs = presence_prob.reshape(-1)

top_values, top_indices = torch.topk(flat_probs, TOP_K)

events = []

for flat_idx in top_indices:
    channel = flat_idx // (128 * 200)
    remainder = flat_idx % (128 * 200)

    pitch = remainder // 200
    time = remainder % 200

    channel = channel.item()
    pitch = pitch.item()
    time = time.item()

    vel = velocity[channel, pitch, time].item()

    events.append([channel, pitch, time, vel])

events = np.array(events, dtype=np.float32)

np.save(OUTPUT_PATH, events)

print("Eventi salvati:", len(events))
print("Probabilità minima tenuta:", top_values.min().item())
print("Probabilità massima tenuta:", top_values.max().item())
print("File:", OUTPUT_PATH)