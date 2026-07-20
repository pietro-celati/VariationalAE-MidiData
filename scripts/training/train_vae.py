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

PRETRAINED_AE_PATH = "checkpoints/best_autoencoder.pth"

CHECKPOINT_PATH = "checkpoints/vae_training_checkpoint.pth"
BEST_MODEL_PATH = "checkpoints/best_vae.pth"
TRAINING_HISTORY_PATH = "results/vae_training_history.json"

RANDOM_SEED = 42

VALIDATION_FRACTION = 0.10

BATCH_SIZE = 8

# Ogni quanti batch di training eseguire la validation.
VALIDATE_EVERY_BATCHES = 5000

# Validation fissa per monitorare il training.
MONITOR_VALIDATION_WINDOWS = 10000

# Numero massimo di validation.
MAX_VALIDATION_STEPS = 50

# Stop se F1 non migliora per N validation consecutive.
# Attivo solo DOPO il KL warm-up.
EARLY_STOPPING_PATIENCE = 4

# Checkpoint interno al blocco.
SAVE_EVERY_BATCHES = 500

NUM_WORKERS = 4


MODEL_CONFIG = {
    "latent_size": 2048,
    "base_channels": 32,
    "num_downsampling_layers": 3,
    "kernel_size": 5,
    "use_batch_norm": True,
    "dropout": 0.0,
}


POS_WEIGHT = 9.297512509087898
LEARNING_RATE = 0.00032255711552777307
VELOCITY_LOSS_WEIGHT = 0.27645651498217905


# ============================================================
# PARAMETRI VAE
# ============================================================

BETA_START = 0.00001
BETA_MAX = 0.0001

KL_WARMUP_BATCHES = 20000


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
    )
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
# MODELLO
# ============================================================

model = MidiVAE(
    **MODEL_CONFIG
).to(device)


# ============================================================
# CARICAMENTO AUTOENCODER PREALLENATO
# ============================================================

pretrained_checkpoint = torch.load(
    PRETRAINED_AE_PATH,
    map_location=device,
    weights_only=False,
)


model.autoencoder.load_state_dict(
    pretrained_checkpoint["model_state"]
)


print()
print("Pesi AE preallenati caricati nel VAE.")


# ============================================================
# OPTIMIZER
# ============================================================

AE_LEARNING_RATE = 0.00001
VAE_HEADS_LEARNING_RATE = 0.00001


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
# RECONSTRUCTION LOSS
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

    beta = (
        BETA_START
        + (BETA_MAX - BETA_START) * progress
    )

    return beta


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

                # In validation usiamo mu direttamente.
                # Così la ricostruzione è deterministica.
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


            kl = kl_divergence(
                mu.float(),
                logvar.float(),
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
    best_f1,
    best_validation_result,
    validation_steps_without_improvement,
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

        "best_f1": best_f1,

        "best_validation_result": (
            best_validation_result
        ),

        "validation_steps_without_improvement": (
            validation_steps_without_improvement
        ),

        "history": history,

        "model_config": MODEL_CONFIG,

        "pos_weight": POS_WEIGHT,
        "learning_rate": LEARNING_RATE,

        "velocity_loss_weight": (
            VELOCITY_LOSS_WEIGHT
        ),

        "beta_max": BETA_MAX,

        "kl_warmup_batches": (
            KL_WARMUP_BATCHES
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


best_f1 = -1.0

best_validation_result = None


validation_steps_without_improvement = 0


history = []


# ============================================================
# LOAD CHECKPOINT VAE
# ============================================================

if os.path.exists(CHECKPOINT_PATH):

    print()
    print("Checkpoint VAE trovato:")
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


    best_f1 = checkpoint.get(
        "best_f1",
        -1.0,
    )


    best_validation_result = checkpoint.get(
        "best_validation_result",
        None,
    )


    validation_steps_without_improvement = (
        checkpoint.get(
            "validation_steps_without_improvement",
            0,
        )
    )


    history = checkpoint.get(
        "history",
        [],
    )


    print("Ripresa VAE.")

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

    # --------------------------------------------------------
    # CREA O RECUPERA ORDINE DELL'EPOCA
    # --------------------------------------------------------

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


        # KL in float32 per maggiore stabilità numerica.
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
                    logvar_float = logvar.float()

                    std_debug = torch.exp(
                        0.5 * logvar_float
                    )

        if global_train_batches % 100 == 0:
            with torch.no_grad():

                (
                    debug_mu,
                    debug_logvar,
                    debug_raw_logvar,
                ) = model.encode_with_debug(batch)

                logvar_float = (
                    debug_logvar.float()
                )

                raw_logvar_float = (
                    debug_raw_logvar.float()
                )

                std_debug = torch.exp(
                    0.5 * logvar_float
                )

                print(
                    "DEBUG LATENT | "
                    f"mu_min={debug_mu.float().min().item():.3f} | "
                    f"mu_max={debug_mu.float().max().item():.3f} | "
                    f"raw_logvar_min={raw_logvar_float.min().item():.3f} | "
                    f"raw_logvar_max={raw_logvar_float.max().item():.3f} | "
                    f"logvar_min={logvar_float.min().item():.3f} | "
                    f"logvar_max={logvar_float.max().item():.3f} | "
                    f"std_max={std_debug.max().item():.3f} | "
                    f"logvar_at_min="
                    f"{(logvar_float <= -9.999).float().mean().item():.4f} | "
                    f"logvar_at_max="
                    f"{(logvar_float >= 3.999).float().mean().item():.4f} | "
                    f"mu_finite={torch.isfinite(debug_mu).all().item()} | "
                    f"raw_logvar_finite="
                    f"{torch.isfinite(raw_logvar_float).all().item()} | "
                    f"std_finite="
                    f"{torch.isfinite(std_debug).all().item()}"
                )



        if global_train_batches % 100 == 0:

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
        # CHECKPOINT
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

                best_f1=best_f1,

                best_validation_result=(
                    best_validation_result
                ),

                validation_steps_without_improvement=(
                    validation_steps_without_improvement
                ),

                history=history,
            )


            print(
                "Checkpoint VAE salvato al train batch:",
                global_train_batches,
            )


        # ----------------------------------------------------
        # VALIDATION PERIODICA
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


            current_beta = get_beta(
                global_train_batches
            )


            print()
            print("#" * 80)


            print(
                f"VALIDATION STEP "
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
                f"Recon="
                f"{validation_result['reconstruction_loss']:.5f} | "
                f"KL="
                f"{validation_result['kl']:.5f} | "
                f"beta="
                f"{current_beta:.8f}"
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


            if current_f1 > best_f1:

                best_f1 = current_f1


                best_validation_result = (
                    validation_result
                )


                validation_steps_without_improvement = 0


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

                        "beta_max": BETA_MAX,

                        "kl_warmup_batches": (
                            KL_WARMUP_BATCHES
                        ),
                    },

                    BEST_MODEL_PATH,
                )


                print(
                    "NUOVO MIGLIOR VAE SALVATO."
                )


            else:

                # Durante il warm-up non facciamo early stopping.
                if (
                    global_train_batches
                    >= KL_WARMUP_BATCHES
                ):

                    validation_steps_without_improvement += 1

                else:

                    validation_steps_without_improvement = 0


            if (
                global_train_batches
                < KL_WARMUP_BATCHES
            ):

                print(
                    "KL warm-up attivo: "
                    "early stopping sospeso."
                )


            print(
                "Validation consecutive "
                "senza miglioramento:",
                validation_steps_without_improvement,
                "/",
                EARLY_STOPPING_PATIENCE,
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

                best_f1=best_f1,

                best_validation_result=(
                    best_validation_result
                ),

                validation_steps_without_improvement=(
                    validation_steps_without_improvement
                ),

                history=history,
            )


            model.train()


            if (
                global_train_batches
                >= KL_WARMUP_BATCHES
                and validation_steps_without_improvement
                >= EARLY_STOPPING_PATIENCE
            ):

                print()
                print("EARLY STOPPING VAE.")

                stop_training = True

                break


            if (
                validation_step
                >= MAX_VALIDATION_STEPS
            ):

                stop_training = True

                break


    # --------------------------------------------------------
    # FINE EPOCA DATASET
    # --------------------------------------------------------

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
print("TRAINING VAE TERMINATO")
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
    "Best validation F1:",
    best_f1,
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
    "Best VAE:",
    BEST_MODEL_PATH,
)