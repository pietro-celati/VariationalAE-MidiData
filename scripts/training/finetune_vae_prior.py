import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from midi_vae.dataset import SparseMidiDataset
from midi_vae.vae_model import MidiVAE
from midi_vae.vae_loss import kl_divergence


# ============================================================
# CONFIGURAZIONE
# ============================================================

PROCESSED_DIR = "data/processed"
SPLIT_PATH = "song_split.json"

# Partiamo dal miglior VAE già addestrato.
PRETRAINED_VAE_PATH = "checkpoints/best_vae.pth"

# File separati: non sovrascriviamo mai best_vae.pth.
CHECKPOINT_PATH = "checkpoints/prior_finetune_checkpoint.pth"
BEST_MODEL_PATH = "checkpoints/best_vae_prior.pth"
TRAINING_HISTORY_PATH = "results/prior_finetune_history.json"

RANDOM_SEED = 42

VALIDATION_FRACTION = 0.10
BATCH_SIZE = 8
NUM_WORKERS = 4

# Fine-tuning breve: validation ogni 2500 batch, massimo 10k batch.
VALIDATE_EVERY_BATCHES = 2500
MAX_VALIDATION_STEPS = 4
SAVE_EVERY_BATCHES = 500

# Stesso monitor fisso usato nel training VAE.
MONITOR_VALIDATION_WINDOWS = 10000

MODEL_CONFIG = {
    "latent_size": 2048,
    "base_channels": 32,
    "num_downsampling_layers": 3,
    "kernel_size": 5,
    "use_batch_norm": True,
    "dropout": 0.0,
}

POS_WEIGHT = 9.297512509087898
VELOCITY_LOSS_WEIGHT = 0.27645651498217905

# Learning rate molto bassi: il modello parte già da un buon checkpoint.
AE_LEARNING_RATE = 0.000005
VAE_HEADS_LEARNING_RATE = 0.00001

# Più pressione verso N(0, I), ma in modo graduale.
BETA_START = 0.0001
BETA_MAX = 0.001
KL_WARMUP_BATCHES = 10000

# Accettiamo esplicitamente un trade-off, ma non un collasso.
MIN_ACCEPTABLE_F1 = 0.70
MAX_ACCEPTABLE_RECON = 0.030

# Campioni fissi dal prior per una diagnostica riproducibile.
NUM_PRIOR_DIAGNOSTIC_SAMPLES = 32
PRIOR_DIAGNOSTIC_SEED = 2026

THRESHOLDS = [
    round(value / 100, 2)
    for value in range(50, 100)
]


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
# SEED
# ============================================================

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


# ============================================================
# SPLIT TRAIN / VALIDATION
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
    ),
)

validation_songs = development_songs[
    :num_validation_songs
]

train_songs = development_songs[
    num_validation_songs:
]

print("Canzoni train:", len(train_songs))
print("Canzoni validation:", len(validation_songs))

train_dataset = SparseMidiDataset(
    PROCESSED_DIR,
    allowed_songs=train_songs,
)

full_validation_dataset = SparseMidiDataset(
    PROCESSED_DIR,
    allowed_songs=validation_songs,
)

print("Finestre train:", len(train_dataset))
print(
    "Finestre validation totali:",
    len(full_validation_dataset),
)


# ============================================================
# SUBSET VALIDATION FISSO
# ============================================================

validation_generator = torch.Generator()
validation_generator.manual_seed(
    RANDOM_SEED + 1000
)

if (
    len(full_validation_dataset)
    > MONITOR_VALIDATION_WINDOWS
):
    validation_indices = torch.randperm(
        len(full_validation_dataset),
        generator=validation_generator,
    )[:MONITOR_VALIDATION_WINDOWS].tolist()

    validation_dataset = Subset(
        full_validation_dataset,
        validation_indices,
    )
else:
    validation_dataset = full_validation_dataset

print(
    "Finestre validation monitor:",
    len(validation_dataset),
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=USE_AMP,
    persistent_workers=NUM_WORKERS > 0,
)


# ============================================================
# PRIOR DIAGNOSTICO FISSO
# ============================================================

prior_generator = torch.Generator(
    device=device
)

prior_generator.manual_seed(
    PRIOR_DIAGNOSTIC_SEED
)

fixed_prior_z = torch.randn(
    NUM_PRIOR_DIAGNOSTIC_SAMPLES,
    MODEL_CONFIG["latent_size"],
    generator=prior_generator,
    device=device,
)


# ============================================================
# MODELLO: CARICAMENTO BEST VAE
# ============================================================

model = MidiVAE(
    **MODEL_CONFIG
).to(device)

pretrained_checkpoint = torch.load(
    PRETRAINED_VAE_PATH,
    map_location=device,
    weights_only=False,
)

model.load_state_dict(
    pretrained_checkpoint["model_state"]
)

original_threshold = pretrained_checkpoint[
    "threshold"
]

print()
print("Best VAE caricato per il prior fine-tuning.")
print("Threshold VAE iniziale:", original_threshold)


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = torch.optim.Adam(
    [
        {
            "params": model.autoencoder.parameters(),
            "lr": AE_LEARNING_RATE,
        },
        {
            "params": model.mu_layer.parameters(),
            "lr": VAE_HEADS_LEARNING_RATE,
        },
        {
            "params": model.logvar_layer.parameters(),
            "lr": VAE_HEADS_LEARNING_RATE,
        },
    ]
)

presence_loss_function = nn.BCEWithLogitsLoss(
    pos_weight=torch.tensor(
        POS_WEIGHT,
        device=device,
    )
)

scaler = torch.amp.GradScaler(
    device.type,
    enabled=USE_AMP,
)


# ============================================================
# LOSS
# ============================================================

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
        + VELOCITY_LOSS_WEIGHT
        * velocity_loss
    )

    return (
        reconstruction_loss,
        presence_loss,
        velocity_loss,
    )


# ============================================================
# BETA WARM-UP
# ============================================================

def get_beta(global_train_batches):
    progress = min(
        global_train_batches
        / KL_WARMUP_BATCHES,
        1.0,
    )

    return (
        BETA_START
        + (BETA_MAX - BETA_START)
        * progress
    )


# ============================================================
# VALIDATION
# ============================================================

def evaluate_model():
    model.eval()

    stats = {
        threshold: {
            "tp": 0,
            "fp": 0,
            "fn": 0,
        }
        for threshold in THRESHOLDS
    }

    total_velocity_error = 0.0
    total_velocity_values = 0

    total_reconstruction_loss = 0.0
    total_kl = 0.0
    total_validation_windows = 0

    total_mu_sum = 0.0
    total_mu_squared_sum = 0.0
    total_mu_values = 0

    total_logvar_sum = 0.0
    total_logvar_squared_sum = 0.0
    total_logvar_values = 0

    with torch.no_grad():
        for batch in validation_loader:
            batch = batch.to(
                device,
                non_blocking=True,
            )

            with torch.autocast(
                device_type=device.type,
                enabled=USE_AMP,
            ):
                # Validation deterministica: usiamo mu.
                mu, logvar = model.encode(batch)

                note_logits, velocity = model.decode(
                    mu
                )

                reconstruction_loss, _, _ = (
                    compute_reconstruction_loss(
                        note_logits,
                        velocity,
                        batch,
                    )
                )

            mu_float = mu.float()
            logvar_float = logvar.float()

            kl = kl_divergence(
                mu_float,
                logvar_float,
            )

            current_batch_size = batch.shape[0]

            total_reconstruction_loss += (
                reconstruction_loss.item()
                * current_batch_size
            )

            total_kl += (
                kl.item()
                * current_batch_size
            )

            total_validation_windows += (
                current_batch_size
            )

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

            presence_probability = torch.sigmoid(
                note_logits
            )

            positive_mask = batch > 0
            zero_mask = batch == 0

            if positive_mask.any():
                velocity_errors = torch.abs(
                    velocity[positive_mask]
                    - batch[positive_mask]
                )

                total_velocity_error += (
                    velocity_errors
                    .float()
                    .sum()
                    .item()
                )

                total_velocity_values += (
                    velocity_errors.numel()
                )

            for threshold in THRESHOLDS:
                predicted_positive = (
                    presence_probability > threshold
                )

                stats[threshold]["tp"] += (
                    predicted_positive
                    & positive_mask
                ).sum().item()

                stats[threshold]["fp"] += (
                    predicted_positive
                    & zero_mask
                ).sum().item()

                stats[threshold]["fn"] += (
                    (~predicted_positive)
                    & positive_mask
                ).sum().item()

    best_result = None

    for threshold in THRESHOLDS:
        tp = stats[threshold]["tp"]
        fp = stats[threshold]["fp"]
        fn = stats[threshold]["fn"]

        precision = (
            tp / (tp + fp)
            if tp + fp > 0
            else 0.0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn > 0
            else 0.0
        )

        f1 = (
            2 * precision * recall
            / (precision + recall)
            if precision + recall > 0
            else 0.0
        )

        result = {
            "threshold": threshold,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

        if (
            best_result is None
            or f1 > best_result["f1"]
        ):
            best_result = result

    best_result["velocity_mae"] = (
        total_velocity_error
        / total_velocity_values
        if total_velocity_values > 0
        else 0.0
    )

    best_result["reconstruction_loss"] = (
        total_reconstruction_loss
        / total_validation_windows
    )

    best_result["kl"] = (
        total_kl
        / total_validation_windows
    )

    mu_mean = (
        total_mu_sum
        / total_mu_values
    )

    mu_variance = (
        total_mu_squared_sum
        / total_mu_values
        - mu_mean ** 2
    )

    best_result["mu_mean"] = mu_mean
    best_result["mu_std"] = max(
        mu_variance,
        0.0,
    ) ** 0.5

    logvar_mean = (
        total_logvar_sum
        / total_logvar_values
    )

    logvar_variance = (
        total_logvar_squared_sum
        / total_logvar_values
        - logvar_mean ** 2
    )

    best_result["logvar_mean"] = logvar_mean
    best_result["logvar_std"] = max(
        logvar_variance,
        0.0,
    ) ** 0.5

    # --------------------------------------------------------
    # DIAGNOSTICA DIRETTA DEL PRIOR N(0, I)
    # --------------------------------------------------------

    with torch.autocast(
        device_type=device.type,
        enabled=USE_AMP,
    ):
        prior_logits, _ = model.decode(
            fixed_prior_z
        )

    prior_presence = torch.sigmoid(
        prior_logits
    ).float()

    current_threshold = best_result[
        "threshold"
    ]

    prior_predicted = (
        prior_presence > current_threshold
    )

    cells_per_sample = prior_predicted.flatten(
        start_dim=1
    ).sum(dim=1)

    best_result["prior_max_presence"] = (
        prior_presence.max().item()
    )

    best_result["prior_mean_presence"] = (
        prior_presence.mean().item()
    )

    best_result["prior_cells_above_threshold"] = (
        prior_predicted.sum().item()
    )

    best_result["prior_mean_cells_per_sample"] = (
        cells_per_sample
        .float()
        .mean()
        .item()
    )

    best_result["prior_nonempty_samples"] = (
        (cells_per_sample > 0)
        .sum()
        .item()
    )

    return best_result


# ============================================================
# CHECKPOINT
# ============================================================

def save_checkpoint(
    epoch,
    next_batch_index,
    epoch_indices,
    global_train_batches,
    validation_step,
    best_kl,
    best_f1,
    best_validation_result,
    history,
):
    checkpoint = {
        "epoch": epoch,
        "next_batch_index": next_batch_index,
        "epoch_indices": epoch_indices,

        "global_train_batches": global_train_batches,
        "validation_step": validation_step,

        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),

        "best_kl": best_kl,
        "best_f1": best_f1,

        "best_validation_result": (
            best_validation_result
        ),

        "history": history,

        "model_config": MODEL_CONFIG,

        "pos_weight": POS_WEIGHT,

        "velocity_loss_weight": (
            VELOCITY_LOSS_WEIGHT
        ),

        "ae_learning_rate": (
            AE_LEARNING_RATE
        ),

        "vae_heads_learning_rate": (
            VAE_HEADS_LEARNING_RATE
        ),

        "beta_start": BETA_START,
        "beta_max": BETA_MAX,

        "kl_warmup_batches": (
            KL_WARMUP_BATCHES
        ),

        "min_acceptable_f1": (
            MIN_ACCEPTABLE_F1
        ),

        "max_acceptable_recon": (
            MAX_ACCEPTABLE_RECON
        ),
    }

    torch.save(
        checkpoint,
        CHECKPOINT_PATH,
    )


# ============================================================
# STATO INIZIALE
# ============================================================

current_epoch = 0
next_batch_index = 0
saved_epoch_indices = None

global_train_batches = 0
validation_step = 0

best_kl = float("inf")
best_f1 = -1.0
best_validation_result = None

history = []


# ============================================================
# RIPRESA DEL SOLO FINE-TUNING
# ============================================================

if os.path.exists(CHECKPOINT_PATH):
    print()
    print("Checkpoint prior fine-tuning trovato:")
    print(CHECKPOINT_PATH)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state"]
    )

    scaler.load_state_dict(
        checkpoint["scaler_state"]
    )

    current_epoch = checkpoint["epoch"]

    next_batch_index = checkpoint[
        "next_batch_index"
    ]

    saved_epoch_indices = checkpoint[
        "epoch_indices"
    ]

    global_train_batches = checkpoint.get(
        "global_train_batches",
        next_batch_index,
    )

    validation_step = checkpoint.get(
        "validation_step",
        0,
    )

    best_kl = checkpoint.get(
        "best_kl",
        float("inf"),
    )

    best_f1 = checkpoint.get(
        "best_f1",
        -1.0,
    )

    best_validation_result = checkpoint.get(
        "best_validation_result",
        None,
    )

    history = checkpoint.get(
        "history",
        [],
    )

    print("Ripresa prior fine-tuning.")
    print(
        "Epoca dataset:",
        current_epoch + 1,
    )
    print(
        "Batch epoca:",
        next_batch_index,
    )
    print(
        "Batch training globali:",
        global_train_batches,
    )
    print(
        "Validation step:",
        validation_step,
    )


# ============================================================
# TRAINING
# ============================================================

training_start_time = time.time()
stop_training = False

while (
    validation_step < MAX_VALIDATION_STEPS
    and not stop_training
):
    if saved_epoch_indices is not None:
        epoch_indices = saved_epoch_indices
    else:
        generator = torch.Generator()
        generator.manual_seed(
            RANDOM_SEED + current_epoch
        )

        epoch_indices = torch.randperm(
            len(train_dataset),
            generator=generator,
        ).tolist()

    total_epoch_batches = (
        len(epoch_indices)
        + BATCH_SIZE
        - 1
    ) // BATCH_SIZE

    remaining_start = (
        next_batch_index * BATCH_SIZE
    )

    remaining_indices = epoch_indices[
        remaining_start:
    ]

    epoch_dataset = Subset(
        train_dataset,
        remaining_indices,
    )

    train_loader = DataLoader(
        epoch_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=USE_AMP,
        persistent_workers=NUM_WORKERS > 0,
    )

    print()
    print("=" * 80)
    print(
        f"PRIOR FINE-TUNING - "
        f"EPOCA DATASET {current_epoch + 1}"
    )
    print(
        f"Riparto dal batch "
        f"{next_batch_index}/"
        f"{total_epoch_batches}"
    )
    print("=" * 80)

    for local_batch_index, batch in enumerate(
        train_loader
    ):
        current_batch_index = (
            next_batch_index
            + local_batch_index
        )

        batch = batch.to(
            device,
            non_blocking=True,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        beta = get_beta(
            global_train_batches
        )

        with torch.autocast(
            device_type=device.type,
            enabled=USE_AMP,
        ):
            (
                note_logits,
                velocity,
                mu,
                logvar,
            ) = model(batch)

            (
                reconstruction_loss,
                presence_loss,
                velocity_loss,
            ) = compute_reconstruction_loss(
                note_logits,
                velocity,
                batch,
            )

        kl = kl_divergence(
            mu.float(),
            logvar.float(),
        )

        loss = (
            reconstruction_loss
            + beta * kl
        )

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        scaler.step(optimizer)
        scaler.update()

        global_train_batches += 1

        if global_train_batches % 100 == 0:
            with torch.no_grad():
                mu_float = mu.float()
                logvar_float = logvar.float()

                std_debug = torch.exp(
                    0.5 * logvar_float
                )

                print(
                    "DEBUG LATENT | "
                    f"mu_min={mu_float.min().item():.3f} | "
                    f"mu_max={mu_float.max().item():.3f} | "
                    f"logvar_min={logvar_float.min().item():.3f} | "
                    f"logvar_max={logvar_float.max().item():.3f} | "
                    f"std_max={std_debug.max().item():.3f} | "
                    f"logvar_at_min="
                    f"{(logvar_float <= -9.999).float().mean().item():.4f} | "
                    f"logvar_at_max="
                    f"{(logvar_float >= 3.999).float().mean().item():.4f} | "
                    f"mu_finite="
                    f"{torch.isfinite(mu_float).all().item()} | "
                    f"logvar_finite="
                    f"{torch.isfinite(logvar_float).all().item()} | "
                    f"std_finite="
                    f"{torch.isfinite(std_debug).all().item()}"
                )

            print(
                f"Train batch globale "
                f"{global_train_batches} | "
                f"batch epoca "
                f"{current_batch_index}/"
                f"{total_epoch_batches} | "
                f"loss={loss.item():.5f} | "
                f"recon={reconstruction_loss.item():.5f} | "
                f"KL={kl.item():.5f} | "
                f"beta={beta:.8f}"
            )

        # ----------------------------------------------------
        # CHECKPOINT PERIODICO
        # ----------------------------------------------------

        if (
            global_train_batches
            % SAVE_EVERY_BATCHES
            == 0
        ):
            save_checkpoint(
                epoch=current_epoch,
                next_batch_index=(
                    current_batch_index + 1
                ),
                epoch_indices=epoch_indices,
                global_train_batches=(
                    global_train_batches
                ),
                validation_step=validation_step,
                best_kl=best_kl,
                best_f1=best_f1,
                best_validation_result=(
                    best_validation_result
                ),
                history=history,
            )

            print(
                "Checkpoint prior fine-tuning "
                "salvato al train batch:",
                global_train_batches,
            )

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        if (
            global_train_batches
            % VALIDATE_EVERY_BATCHES
            == 0
        ):
            validation_step += 1
            validation_start = time.time()

            validation_result = evaluate_model()

            validation_minutes = (
                time.time()
                - validation_start
            ) / 60

            current_f1 = validation_result["f1"]
            current_kl = validation_result["kl"]
            current_recon = validation_result[
                "reconstruction_loss"
            ]

            current_beta = get_beta(
                global_train_batches
            )

            print()
            print("#" * 80)
            print(
                f"PRIOR VALIDATION STEP "
                f"{validation_step}"
            )
            print(
                "Train batch globali:",
                global_train_batches,
            )

            print(
                f"F1={current_f1:.4f} | "
                f"P={validation_result['precision']:.4f} | "
                f"R={validation_result['recall']:.4f} | "
                f"thr={validation_result['threshold']:.2f} | "
                f"MAE={validation_result['velocity_mae']:.4f}"
            )

            print(
                f"Recon={current_recon:.5f} | "
                f"KL={current_kl:.5f} | "
                f"beta={current_beta:.8f}"
            )

            print(
                f"Mu mean="
                f"{validation_result['mu_mean']:.4f} | "
                f"Mu std="
                f"{validation_result['mu_std']:.4f} | "
                f"Logvar mean="
                f"{validation_result['logvar_mean']:.4f} | "
                f"Logvar std="
                f"{validation_result['logvar_std']:.4f}"
            )

            print(
                f"PRIOR | max presence="
                f"{validation_result['prior_max_presence']:.4f} | "
                f"mean presence="
                f"{validation_result['prior_mean_presence']:.8f} | "
                f"cells > thr="
                f"{validation_result['prior_cells_above_threshold']} | "
                f"mean cells/sample="
                f"{validation_result['prior_mean_cells_per_sample']:.2f} | "
                f"nonempty samples="
                f"{validation_result['prior_nonempty_samples']}/"
                f"{NUM_PRIOR_DIAGNOSTIC_SAMPLES}"
            )

            print(
                "Tempo validation:",
                f"{validation_minutes:.1f} min",
            )

            print("#" * 80)
            print()

            step_result = {
                "validation_step": validation_step,
                "global_train_batches": (
                    global_train_batches
                ),
                "dataset_epoch": (
                    current_epoch + 1
                ),
                "beta": current_beta,
                **validation_result,
            }

            history.append(step_result)

            with open(
                TRAINING_HISTORY_PATH,
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(
                    history,
                    file,
                    indent=2,
                )

            is_acceptable = (
                current_f1 >= MIN_ACCEPTABLE_F1
                and current_recon
                <= MAX_ACCEPTABLE_RECON
            )

            has_better_kl = (
                current_kl < best_kl
            )

            if is_acceptable and has_better_kl:
                best_f1 = current_f1
                best_kl = current_kl
                best_validation_result = (
                    validation_result
                )

                torch.save(
                    {
                        "model_state": (
                            model.state_dict()
                        ),
                        "model_config": MODEL_CONFIG,
                        "threshold": (
                            validation_result[
                                "threshold"
                            ]
                        ),
                        "validation_result": (
                            validation_result
                        ),
                        "global_train_batches": (
                            global_train_batches
                        ),
                        "validation_step": (
                            validation_step
                        ),
                        "beta": current_beta,
                        "beta_start": BETA_START,
                        "beta_max": BETA_MAX,
                        "kl_warmup_batches": (
                            KL_WARMUP_BATCHES
                        ),
                        "selection_rule": (
                            "minimum KL subject to "
                            "F1 >= 0.70 and recon <= 0.030"
                        ),
                    },
                    BEST_MODEL_PATH,
                )

                print(
                    "NUOVO MIGLIOR VAE PRIOR SALVATO."
                )
            else:
                if not is_acceptable:
                    print(
                        "Checkpoint non salvato: "
                        "qualità di ricostruzione "
                        "sotto il limite accettabile."
                    )
                else:
                    print(
                        "Checkpoint non salvato: "
                        "KL non migliore."
                    )

            save_checkpoint(
                epoch=current_epoch,
                next_batch_index=(
                    current_batch_index + 1
                ),
                epoch_indices=epoch_indices,
                global_train_batches=(
                    global_train_batches
                ),
                validation_step=validation_step,
                best_kl=best_kl,
                best_f1=best_f1,
                best_validation_result=(
                    best_validation_result
                ),
                history=history,
            )

            model.train()

            if (
                validation_step
                >= MAX_VALIDATION_STEPS
            ):
                stop_training = True
                break

    if not stop_training:
        current_epoch += 1
        next_batch_index = 0
        saved_epoch_indices = None
    else:
        break


# ============================================================
# FINE
# ============================================================

total_hours = (
    time.time()
    - training_start_time
) / 3600

print()
print("=" * 80)
print("PRIOR FINE-TUNING TERMINATO")
print("=" * 80)

print(
    "Batch training totali:",
    global_train_batches,
)

print(
    "Validation step:",
    validation_step,
)

print(
    "Best validation F1 accettabile:",
    best_f1,
)

print(
    "Best KL accettabile:",
    best_kl,
)

print(
    "Best validation result:",
    best_validation_result,
)

print(
    "Tempo sessione:",
    f"{total_hours:.2f} ore",
)

print(
    "Best VAE prior:",
    BEST_MODEL_PATH,
)