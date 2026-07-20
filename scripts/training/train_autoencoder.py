import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from midi_vae.dataset import SparseMidiDataset
from midi_vae.model import MidiAutoencoder


# ============================================================
# CONFIGURAZIONE
# ============================================================

PROCESSED_DIR = "data/processed"
SPLIT_PATH = "song_split.json"

CHECKPOINT_PATH = "checkpoints/final_training_checkpoint.pth"
BEST_MODEL_PATH = "checkpoints/best_autoencoder.pth"
TRAINING_HISTORY_PATH = "results/final_training_history.json"

RANDOM_SEED = 42

VALIDATION_FRACTION = 0.10

BATCH_SIZE = 8

# Ogni quanti batch di training eseguire la validation.
VALIDATE_EVERY_BATCHES = 5000

# Validation fissa per monitorare il training.
# Non usiamo tutte le 36k finestre a ogni controllo:
# sarebbe troppo lento.
MONITOR_VALIDATION_WINDOWS = 10000

# Numero massimo di blocchi train -> validation.
MAX_VALIDATION_STEPS = 50

# Stop se F1 non migliora per N validation consecutive.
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
    len(full_validation_dataset)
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
    len(validation_dataset)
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

model = MidiAutoencoder(
    **MODEL_CONFIG
).to(device)


optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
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

def compute_loss(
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

    return (
        presence_loss
        + VELOCITY_LOSS_WEIGHT * velocity_loss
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
                note_logits, velocity = model(batch)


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
                    velocity_errors.sum().item()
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
# LOAD CHECKPOINT
# ============================================================

if os.path.exists(CHECKPOINT_PATH):

    print()
    print("Checkpoint trovato:")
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


    # Compatibilità col checkpoint del vecchio script.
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


    print("Ripresa.")
    print("Epoca dataset:", current_epoch + 1)
    print("Batch epoca:", next_batch_index)
    print(
        "Batch training globali:",
        global_train_batches
    )
    print("Validation step:", validation_step)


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


        with torch.autocast(
            device_type=device.type,
            enabled=USE_AMP,
        ):

            note_logits, velocity = model(batch)

            loss = compute_loss(
                note_logits,
                velocity,
                batch,
            )


        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()


        global_train_batches += 1


        if global_train_batches % 100 == 0:

            print(
                f"Train batch globale "
                f"{global_train_batches} | "
                f"batch epoca "
                f"{current_batch_index}/"
                f"{total_epoch_batches} | "
                f"loss={loss.item():.5f}"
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
                "Checkpoint salvato al train batch:",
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


            print()
            print("#" * 80)

            print(
                f"VALIDATION STEP "
                f"{validation_step}"
            )

            print(
                "Train batch globali:",
                global_train_batches
            )

            print(
                f"F1={current_f1:.4f} | "
                f"P={validation_result['precision']:.4f} | "
                f"R={validation_result['recall']:.4f} | "
                f"thr={validation_result['threshold']:.2f} | "
                f"MAE={validation_result['velocity_mae']:.4f}"
            )

            print(
                "Tempo validation:",
                f"{validation_minutes:.1f} min"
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
                    },
                    BEST_MODEL_PATH,
                )


                print(
                    "NUOVO MIGLIOR MODELLO SALVATO."
                )


            else:

                validation_steps_without_improvement += 1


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
                validation_steps_without_improvement
                >= EARLY_STOPPING_PATIENCE
            ):

                print()
                print("EARLY STOPPING.")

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
print("TRAINING TERMINATO")
print("=" * 80)

print(
    "Batch training totali:",
    global_train_batches
)

print(
    "Validation step:",
    validation_step
)

print(
    "Best validation F1:",
    best_f1
)

print(
    "Best validation result:",
    best_validation_result
)

print(
    "Tempo sessione:",
    f"{total_hours:.2f} ore"
)

print(
    "Best model:",
    BEST_MODEL_PATH
)