import json

import torch
from torch.utils.data import DataLoader

from midi_vae.dataset import SparseMidiDataset
from midi_vae.model import MidiAutoencoder


# ============================================================
# CONFIGURAZIONE
# ============================================================

PROCESSED_DIR = "data/processed"
SPLIT_PATH = "song_split.json"

MODEL_PATH = "checkpoints/best_autoencoder.pth"
RESULTS_PATH = "results/final_test_results.json"

BATCH_SIZE = 8
NUM_WORKERS = 4


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_AMP = device.type == "cuda"

print("Device:", device)
print("Mixed precision:", USE_AMP)


# ============================================================
# TEST SET
# ============================================================

with open(
    SPLIT_PATH,
    "r",
    encoding="utf-8",
) as file:
    split_data = json.load(file)


test_songs = split_data["test_songs"]


print("Canzoni test:", len(test_songs))


test_dataset = SparseMidiDataset(
    PROCESSED_DIR,
    allowed_songs=test_songs,
)


print("Finestre test:", len(test_dataset))


test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=USE_AMP,
    persistent_workers=NUM_WORKERS > 0,
)


# ============================================================
# MODELLO
# ============================================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False,
)


model_config = checkpoint["model_config"]
threshold = checkpoint["threshold"]


print()
print("Configurazione modello:")
print(model_config)

print("Threshold congelata:", threshold)


model = MidiAutoencoder(
    **model_config
).to(device)


model.load_state_dict(
    checkpoint["model_state"]
)


model.eval()


# ============================================================
# CONTATORI
# ============================================================

total_tp = 0
total_fp = 0
total_fn = 0

total_velocity_error = 0.0
total_velocity_values = 0

total_true_cells = 0
total_zero_cells = 0

total_presence_true = 0.0
total_presence_zero = 0.0


# ============================================================
# TEST
# ============================================================

with torch.no_grad():

    for batch_index, batch in enumerate(test_loader):

        batch = batch.to(
            device,
            non_blocking=True,
        )


        with torch.autocast(
            device_type=device.type,
            enabled=USE_AMP,
        ):

            note_logits, velocity = model(batch)


        presence_probability = torch.sigmoid(
            note_logits
        )


        positive_mask = batch > 0
        zero_mask = batch == 0


        predicted_positive = (
            presence_probability > threshold
        )


        # ----------------------------------------------------
        # PRESENZA NOTE
        # ----------------------------------------------------

        total_tp += (
            predicted_positive
            & positive_mask
        ).sum().item()


        total_fp += (
            predicted_positive
            & zero_mask
        ).sum().item()


        total_fn += (
            (~predicted_positive)
            & positive_mask
        ).sum().item()


        # ----------------------------------------------------
        # STATISTICHE PRESENZA
        # ----------------------------------------------------

        true_cells = positive_mask.sum().item()
        zero_cells = zero_mask.sum().item()


        total_true_cells += true_cells
        total_zero_cells += zero_cells


        if true_cells > 0:

            total_presence_true += (
                presence_probability[
                    positive_mask
                ].float().sum().item()
            )


        if zero_cells > 0:

            total_presence_zero += (
                presence_probability[
                    zero_mask
                ].float().sum().item()
            )


        # ----------------------------------------------------
        # VELOCITY
        # ----------------------------------------------------

        if positive_mask.any():

            velocity_error = torch.abs(
                velocity[positive_mask]
                - batch[positive_mask]
            )


            total_velocity_error += (
                velocity_error.sum().item()
            )


            total_velocity_values += (
                velocity_error.numel()
            )


        # ----------------------------------------------------
        # PROGRESSO
        # ----------------------------------------------------

        if batch_index % 500 == 0:

            print(
                f"Batch test "
                f"{batch_index}/"
                f"{len(test_loader)}"
            )


# ============================================================
# METRICHE FINALI
# ============================================================

precision = (
    total_tp / (total_tp + total_fp)
    if total_tp + total_fp > 0
    else 0.0
)


recall = (
    total_tp / (total_tp + total_fn)
    if total_tp + total_fn > 0
    else 0.0
)


f1 = (
    2 * precision * recall
    / (precision + recall)
    if precision + recall > 0
    else 0.0
)


velocity_mae = (
    total_velocity_error
    / total_velocity_values
    if total_velocity_values > 0
    else 0.0
)


mean_presence_true = (
    total_presence_true
    / total_true_cells
    if total_true_cells > 0
    else 0.0
)


mean_presence_zero = (
    total_presence_zero
    / total_zero_cells
    if total_zero_cells > 0
    else 0.0
)


# ============================================================
# RISULTATI
# ============================================================

results = {
    "num_test_songs": len(test_songs),
    "num_test_windows": len(test_dataset),

    "threshold": threshold,

    "tp": total_tp,
    "fp": total_fp,
    "fn": total_fn,

    "precision": precision,
    "recall": recall,
    "f1": f1,

    "velocity_mae": velocity_mae,

    "mean_presence_true": mean_presence_true,
    "mean_presence_zero": mean_presence_zero,

    "model_config": model_config,
}


print()
print("=" * 80)
print("RISULTATI TEST FINALE")
print("=" * 80)

print("Canzoni test:", len(test_songs))
print("Finestre test:", len(test_dataset))

print()
print("Threshold:", threshold)

print()
print("TP:", total_tp)
print("FP:", total_fp)
print("FN:", total_fn)

print()
print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)

print()
print("Velocity MAE:", velocity_mae)

print()
print(
    "Presenza media note vere:",
    mean_presence_true
)

print(
    "Presenza media zeri:",
    mean_presence_zero
)


with open(
    RESULTS_PATH,
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        results,
        file,
        indent=2,
    )


print()
print(
    "Risultati salvati in:",
    RESULTS_PATH
)