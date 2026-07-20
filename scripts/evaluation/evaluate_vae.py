import json

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from midi_vae.dataset import SparseMidiDataset
from midi_vae.vae_model import MidiVAE
from midi_vae.vae_loss import kl_divergence


# ============================================================
# CONFIGURAZIONE
# ============================================================

PROCESSED_DIR = "data/processed"
SPLIT_PATH = "song_split.json"

MODEL_PATH = "checkpoints/best_vae.pth"
RESULTS_PATH = "results/final_vae_test_results.json"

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
# CHECKPOINT
# ============================================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False,
)


model_config = checkpoint["model_config"]
threshold = checkpoint["threshold"]

pos_weight = checkpoint.get(
    "pos_weight",
    9.297512509087898,
)

velocity_loss_weight = checkpoint.get(
    "velocity_loss_weight",
    0.27645651498217905,
)


print()
print("Configurazione modello:")
print(model_config)

print("Threshold congelata:", threshold)
print("Pos weight:", pos_weight)
print("Velocity loss weight:", velocity_loss_weight)


# ============================================================
# MODELLO
# ============================================================

model = MidiVAE(
    **model_config
).to(device)


model.load_state_dict(
    checkpoint["model_state"]
)


model.eval()


# ============================================================
# LOSS DI RICOSTRUZIONE
# ============================================================

presence_loss_function = nn.BCEWithLogitsLoss(
    pos_weight=torch.tensor(
        pos_weight,
        device=device,
    )
)


def compute_reconstruction_loss(
    note_logits,
    velocity,
    target,
):
    presence_target = (target > 0).float()

    presence_loss = presence_loss_function(
        note_logits,
        presence_target,
    )

    positive_mask = target > 0

    if positive_mask.any():

        velocity_loss = (
            (
                velocity[positive_mask]
                - target[positive_mask]
            ) ** 2
        ).mean()

    else:

        velocity_loss = torch.tensor(
            0.0,
            device=target.device,
        )

    reconstruction_loss = (
        presence_loss
        + velocity_loss_weight
        * velocity_loss
    )

    return (
        reconstruction_loss,
        presence_loss,
        velocity_loss,
    )


# ============================================================
# CONTATORI METRICHE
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
# CONTATORI LOSS
# ============================================================

total_reconstruction_loss = 0.0
total_presence_loss = 0.0
total_velocity_loss = 0.0
total_kl = 0.0

total_test_windows = 0


# ============================================================
# CONTATORI LATENT
# ============================================================

total_mu_sum = 0.0
total_mu_squared_sum = 0.0
total_mu_values = 0


total_logvar_sum = 0.0
total_logvar_squared_sum = 0.0
total_logvar_values = 0


mu_global_min = float("inf")
mu_global_max = float("-inf")

logvar_global_min = float("inf")
logvar_global_max = float("-inf")


# ============================================================
# TEST
# ============================================================

with torch.no_grad():

    for batch_index, batch in enumerate(
        test_loader
    ):

        batch = batch.to(
            device,
            non_blocking=True,
        )


        with torch.autocast(
            device_type=device.type,
            enabled=USE_AMP,
        ):

            # Test deterministico:
            # usiamo mu direttamente e non campioniamo z.
            mu, logvar = model.encode(batch)

            note_logits, velocity = model.decode(
                mu
            )

            (
                reconstruction_loss,
                presence_loss,
                velocity_loss,
            ) = compute_reconstruction_loss(
                note_logits,
                velocity,
                batch,
            )


        # KL in float32 per stabilità.
        mu_float = mu.float()
        logvar_float = logvar.float()

        kl = kl_divergence(
            mu_float,
            logvar_float,
        )


        current_batch_size = batch.shape[0]


        # ----------------------------------------------------
        # LOSS GLOBALI
        # ----------------------------------------------------

        total_reconstruction_loss += (
            reconstruction_loss.item()
            * current_batch_size
        )

        total_presence_loss += (
            presence_loss.item()
            * current_batch_size
        )

        total_velocity_loss += (
            velocity_loss.item()
            * current_batch_size
        )

        total_kl += (
            kl.item()
            * current_batch_size
        )

        total_test_windows += (
            current_batch_size
        )


        # ----------------------------------------------------
        # STATISTICHE LATENT
        # ----------------------------------------------------

        total_mu_sum += (
            mu_float.sum().item()
        )

        total_mu_squared_sum += (
            mu_float.pow(2).sum().item()
        )

        total_mu_values += (
            mu_float.numel()
        )


        total_logvar_sum += (
            logvar_float.sum().item()
        )

        total_logvar_squared_sum += (
            logvar_float.pow(2).sum().item()
        )

        total_logvar_values += (
            logvar_float.numel()
        )


        mu_global_min = min(
            mu_global_min,
            mu_float.min().item(),
        )

        mu_global_max = max(
            mu_global_max,
            mu_float.max().item(),
        )


        logvar_global_min = min(
            logvar_global_min,
            logvar_float.min().item(),
        )

        logvar_global_max = max(
            logvar_global_max,
            logvar_float.max().item(),
        )


        # ----------------------------------------------------
        # PRESENZA NOTE
        # ----------------------------------------------------

        presence_probability = torch.sigmoid(
            note_logits
        )


        positive_mask = batch > 0
        zero_mask = batch == 0


        predicted_positive = (
            presence_probability > threshold
        )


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
                ]
                .float()
                .sum()
                .item()
            )


        if zero_cells > 0:

            total_presence_zero += (
                presence_probability[
                    zero_mask
                ]
                .float()
                .sum()
                .item()
            )


        # ----------------------------------------------------
        # VELOCITY MAE
        # ----------------------------------------------------

        if positive_mask.any():

            velocity_error = torch.abs(
                velocity[positive_mask]
                - batch[positive_mask]
            )


            total_velocity_error += (
                velocity_error
                .float()
                .sum()
                .item()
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


mean_reconstruction_loss = (
    total_reconstruction_loss
    / total_test_windows
)


mean_presence_loss = (
    total_presence_loss
    / total_test_windows
)


mean_velocity_loss = (
    total_velocity_loss
    / total_test_windows
)


mean_kl = (
    total_kl
    / total_test_windows
)


# ============================================================
# STATISTICHE LATENT FINALI
# ============================================================

mu_mean = (
    total_mu_sum
    / total_mu_values
)


mu_variance = (
    total_mu_squared_sum
    / total_mu_values
    - mu_mean ** 2
)


mu_variance = max(
    mu_variance,
    0.0,
)


mu_std = mu_variance ** 0.5


logvar_mean = (
    total_logvar_sum
    / total_logvar_values
)


logvar_variance = (
    total_logvar_squared_sum
    / total_logvar_values
    - logvar_mean ** 2
)


logvar_variance = max(
    logvar_variance,
    0.0,
)


logvar_std = logvar_variance ** 0.5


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

    "reconstruction_loss": (
        mean_reconstruction_loss
    ),

    "presence_loss": (
        mean_presence_loss
    ),

    "velocity_loss": (
        mean_velocity_loss
    ),

    "kl": mean_kl,

    "mu_mean": mu_mean,
    "mu_std": mu_std,
    "mu_min": mu_global_min,
    "mu_max": mu_global_max,

    "logvar_mean": logvar_mean,
    "logvar_std": logvar_std,
    "logvar_min": logvar_global_min,
    "logvar_max": logvar_global_max,

    "model_config": model_config,

    "pos_weight": pos_weight,

    "velocity_loss_weight": (
        velocity_loss_weight
    ),
}


# ============================================================
# STAMPA
# ============================================================

print()
print("=" * 80)
print("RISULTATI TEST FINALE VAE")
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
    mean_presence_true,
)

print(
    "Presenza media zeri:",
    mean_presence_zero,
)


print()
print(
    "Reconstruction loss:",
    mean_reconstruction_loss,
)

print(
    "Presence loss:",
    mean_presence_loss,
)

print(
    "Velocity loss:",
    mean_velocity_loss,
)

print(
    "KL divergence:",
    mean_kl,
)


print()
print("Mu mean:", mu_mean)
print("Mu std:", mu_std)
print("Mu min:", mu_global_min)
print("Mu max:", mu_global_max)


print()
print("Logvar mean:", logvar_mean)
print("Logvar std:", logvar_std)
print("Logvar min:", logvar_global_min)
print("Logvar max:", logvar_global_max)


# ============================================================
# SALVATAGGIO
# ============================================================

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
    RESULTS_PATH,
)