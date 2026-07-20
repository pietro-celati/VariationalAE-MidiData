import random
import torch

from dataset import SparseMidiDataset
from model import MidiAutoencoder


DATASET_DIR = "data/processed"
MODEL_PATH = "autoencoder.pth"
LATENT_SIZE = 1024
NUM_SAMPLES = 100

THRESHOLDS = [0.5, 0.7, 0.8, 0.9]


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset = SparseMidiDataset(DATASET_DIR)

model = MidiAutoencoder(latent_size=LATENT_SIZE).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()


rng = random.Random(42)
indices = rng.sample(range(len(dataset)), NUM_SAMPLES)

total_true_notes = 0
total_velocity_mae = 0.0
total_presence_true = 0.0
total_presence_zero = 0.0

stats = {
    threshold: {
        "tp": 0,
        "fp": 0,
        "fn": 0,
    }
    for threshold in THRESHOLDS
}


with torch.no_grad():
    for idx in indices:
        x = dataset[idx].unsqueeze(0).to(device)

        note_logits, velocity = model(x)
        presence_prob = torch.sigmoid(note_logits)

        positive_mask = x > 0
        zero_mask = x == 0

        true_notes = positive_mask.sum().item()
        total_true_notes += true_notes

        if true_notes == 0:
            continue

        true_values = x[positive_mask]
        pred_velocity = velocity[positive_mask]

        velocity_mae = torch.mean(torch.abs(pred_velocity - true_values)).item()
        total_velocity_mae += velocity_mae

        total_presence_true += presence_prob[positive_mask].mean().item()
        total_presence_zero += presence_prob[zero_mask].mean().item()

        for threshold in THRESHOLDS:
            pred_positive = presence_prob > threshold

            tp = (pred_positive & positive_mask).sum().item()
            fp = (pred_positive & zero_mask).sum().item()
            fn = ((~pred_positive) & positive_mask).sum().item()

            stats[threshold]["tp"] += tp
            stats[threshold]["fp"] += fp
            stats[threshold]["fn"] += fn


print("Finestre analizzate:", NUM_SAMPLES)
print("Note vere totali:", total_true_notes)
print()

print("Velocity MAE media:", total_velocity_mae / NUM_SAMPLES)
print("Presenza media sulle note vere:", total_presence_true / NUM_SAMPLES)
print("Presenza media sugli zeri:", total_presence_zero / NUM_SAMPLES)
print()

for threshold in THRESHOLDS:
    tp = stats[threshold]["tp"]
    fp = stats[threshold]["fp"]
    fn = stats[threshold]["fn"]

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    print(f"Soglia {threshold}")
    print("TP:", tp)
    print("FP:", fp)
    print("FN:", fn)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1:", f1)
    print()