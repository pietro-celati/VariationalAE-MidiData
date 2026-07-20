import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from midi_vae.dataset import SparseMidiDataset
from midi_vae.vae_model import MidiVAE


# ============================================================
# CONFIGURAZIONE
# ============================================================

PROCESSED_DIR = "data/processed"
SPLIT_PATH = "song_split.json"

MODEL_PATH = "checkpoints/best_vae_prior.pth"

OUTPUT_PATH = "checkpoints/empirical_prior_stats.pth"

RANDOM_SEED = 42

VALIDATION_FRACTION = 0.10

NUM_WINDOWS = 5000
BATCH_SIZE = 8
NUM_WORKERS = 4


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

USE_AMP = device.type == "cuda"

print("Device:", device)
print("Mixed precision:", USE_AMP)


# ============================================================
# SEED
# ============================================================

random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


# ============================================================
# STESSO SPLIT TRAIN / VALIDATION DEL TRAINING
# ============================================================

with open(
    SPLIT_PATH,
    "r",
    encoding="utf-8",
) as file:
    split_data = json.load(file)


development_songs = list(
    split_data["development_songs"]
)


rng = random.Random(RANDOM_SEED)
rng.shuffle(development_songs)


num_validation_songs = max(
    1,
    round(
        len(development_songs)
        * VALIDATION_FRACTION
    )
)


validation_songs = development_songs[
    :num_validation_songs
]


validation_dataset_full = SparseMidiDataset(
    PROCESSED_DIR,
    allowed_songs=validation_songs,
)


print(
    "Finestre validation totali:",
    len(validation_dataset_full),
)


# ============================================================
# SUBSET FISSO
# ============================================================

num_windows = min(
    NUM_WINDOWS,
    len(validation_dataset_full),
)


generator = torch.Generator()
generator.manual_seed(
    RANDOM_SEED + 3000
)


indices = torch.randperm(
    len(validation_dataset_full),
    generator=generator,
)[:num_windows].tolist()


validation_dataset = Subset(
    validation_dataset_full,
    indices,
)


validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=USE_AMP,
    persistent_workers=NUM_WORKERS > 0,
)


print(
    "Finestre usate per la stima:",
    len(validation_dataset),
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


model = MidiVAE(
    **model_config
).to(device)


model.load_state_dict(
    checkpoint["model_state"]
)


model.eval()


latent_size = model_config["latent_size"]


# ============================================================
# ACCUMULATORI
# ============================================================

# Servono per stimare:
#
# E[mu]
# E[mu²]
# E[sigma²]
#
# Tutto separatamente per ciascuna delle 2048 dimensioni.

sum_mu = torch.zeros(
    latent_size,
    dtype=torch.float64,
)

sum_mu_squared = torch.zeros(
    latent_size,
    dtype=torch.float64,
)

sum_posterior_variance = torch.zeros(
    latent_size,
    dtype=torch.float64,
)


num_examples = 0


# Per diagnostica globale.
all_mu_for_diagnostics = []


# ============================================================
# ENCODING
# ============================================================

with torch.no_grad():

    for batch_index, batch in enumerate(
        validation_loader
    ):

        batch = batch.to(
            device,
            non_blocking=True,
        )


        with torch.autocast(
            device_type=device.type,
            enabled=USE_AMP,
        ):

            mu, logvar = model.encode(batch)


        # Tutti i calcoli statistici in float64 su CPU.
        mu_cpu = mu.float().cpu().double()

        logvar_cpu = (
            logvar.float().cpu().double()
        )

        posterior_variance_cpu = torch.exp(
            logvar_cpu
        )


        sum_mu += mu_cpu.sum(dim=0)

        sum_mu_squared += (
            mu_cpu.pow(2).sum(dim=0)
        )

        sum_posterior_variance += (
            posterior_variance_cpu.sum(dim=0)
        )


        num_examples += mu_cpu.shape[0]


        # Un sottoinsieme basta per quantili e istogrammi futuri.
        if len(all_mu_for_diagnostics) < 100:
            all_mu_for_diagnostics.append(
                mu_cpu
            )


        if batch_index % 100 == 0:
            print(
                f"Batch {batch_index}/"
                f"{len(validation_loader)}"
            )


# ============================================================
# STATISTICHE PER DIMENSIONE
# ============================================================

latent_mean = (
    sum_mu
    / num_examples
)


mean_mu_squared = (
    sum_mu_squared
    / num_examples
)


# Varianza dei centri mu:
# Var(mu) = E[mu²] - E[mu]²

mu_variance = (
    mean_mu_squared
    - latent_mean.pow(2)
)


mu_variance = torch.clamp(
    mu_variance,
    min=1e-8,
)


mu_std = torch.sqrt(
    mu_variance
)


# Media delle varianze posteriori sigma²(x).

mean_posterior_variance = (
    sum_posterior_variance
    / num_examples
)


# Varianza dei z realmente dati al decoder:
#
# Var(z) = Var(mu) + E[sigma²]

aggregated_z_variance = (
    mu_variance
    + mean_posterior_variance
)


aggregated_z_variance = torch.clamp(
    aggregated_z_variance,
    min=1e-8,
)


aggregated_z_std = torch.sqrt(
    aggregated_z_variance
)


# ============================================================
# DIAGNOSTICA
# ============================================================

diagnostic_mu = torch.cat(
    all_mu_for_diagnostics,
    dim=0,
)


print()
print("=" * 80)
print("STATISTICHE EMPIRICHE")
print("=" * 80)


print("Numero esempi:", num_examples)
print("Latent size:", latent_size)


print()
print("--- Media per dimensione ---")

print(
    "Mean delle 2048 medie:",
    latent_mean.mean().item(),
)

print(
    "Std delle 2048 medie:",
    latent_mean.std().item(),
)

print(
    "Min media dimensionale:",
    latent_mean.min().item(),
)

print(
    "Max media dimensionale:",
    latent_mean.max().item(),
)


print()
print("--- Dispersione dei centri mu ---")

print(
    "Mean mu_std dimensionale:",
    mu_std.mean().item(),
)

print(
    "Median mu_std dimensionale:",
    mu_std.median().item(),
)

print(
    "Min mu_std dimensionale:",
    mu_std.min().item(),
)

print(
    "Max mu_std dimensionale:",
    mu_std.max().item(),
)


print()
print("--- Dispersione aggregata di z ---")

print(
    "Mean aggregated_z_std:",
    aggregated_z_std.mean().item(),
)

print(
    "Median aggregated_z_std:",
    aggregated_z_std.median().item(),
)

print(
    "Min aggregated_z_std:",
    aggregated_z_std.min().item(),
)

print(
    "Max aggregated_z_std:",
    aggregated_z_std.max().item(),
)


print()
print("--- Diagnostica globale mu ---")

print(
    "Mu globale mean:",
    diagnostic_mu.mean().item(),
)

print(
    "Mu globale std:",
    diagnostic_mu.std().item(),
)


quantile_levels = torch.tensor(
    [
        0.001,
        0.01,
        0.05,
        0.50,
        0.95,
        0.99,
        0.999,
    ],
    dtype=torch.float64,
)


quantiles = torch.quantile(
    diagnostic_mu.flatten(),
    quantile_levels,
)


for level, value in zip(
    quantile_levels,
    quantiles,
):
    print(
        f"Mu quantile {level.item():.3f}: "
        f"{value.item():.4f}"
    )


# ============================================================
# SALVATAGGIO
# ============================================================

output = {
    "model_path": MODEL_PATH,
    "num_examples": num_examples,
    "latent_size": latent_size,

    # Gaussiana empirica dei soli centri mu.
    "latent_mean": latent_mean.float(),
    "mu_std": mu_std.float(),

    # Gaussiana empirica dei z effettivi.
    "aggregated_z_std": (
        aggregated_z_std.float()
    ),

    "mean_posterior_variance": (
        mean_posterior_variance.float()
    ),
}


torch.save(
    output,
    OUTPUT_PATH,
)


print()
print(
    "Statistiche salvate in:",
    OUTPUT_PATH,
)