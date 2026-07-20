import copy
import json
import os
import random
import statistics
import time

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

RESULTS_PATH = "confirmation_results.json"
CHECKPOINT_DIR = "confirmation_checkpoints"

RANDOM_SEED = 42

NUM_FOLDS = 3

MAX_TRAIN_WINDOWS = 10_000
MAX_VALIDATION_WINDOWS = 2_000

MAX_EPOCHS = 10
EARLY_STOPPING_PATIENCE = 3

NUM_WORKERS = 4

THRESHOLDS = [
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.82,
    0.84,
    0.86,
    0.88,
    0.90,
    0.92,
    0.94,
    0.96,
    0.98,
]


# ============================================================
# CONFIGURAZIONI FINALISTE
# ============================================================

CANDIDATES = [
    {
        "name": "A_optuna_best",
        "pos_weight": 9.2975,
        "learning_rate": 3.2256e-4,
        "velocity_loss_weight": 0.2765,
    },
    {
        "name": "B_pos10",
        "pos_weight": 10.0,
        "learning_rate": 3.2e-4,
        "velocity_loss_weight": 0.28,
    },
    {
        "name": "C_pos12",
        "pos_weight": 12.0,
        "learning_rate": 3.2e-4,
        "velocity_loss_weight": 0.28,
    },
    {
        "name": "D_lower_lr",
        "pos_weight": 10.0,
        "learning_rate": 2.5e-4,
        "velocity_loss_weight": 0.28,
    },
    {
        "name": "E_velocity035",
        "pos_weight": 10.0,
        "learning_rate": 3.2e-4,
        "velocity_loss_weight": 0.35,
    },
]


# Architettura emersa dallo screening.
MODEL_CONFIG = {
    "latent_size": 2048,
    "base_channels": 32,
    "num_downsampling_layers": 3,
    "kernel_size": 5,
    "use_batch_norm": True,
    "dropout": 0.0,
}

BATCH_SIZE = 8


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_AMP = device.type == "cuda"

print("Device:", device)
print("Mixed precision:", USE_AMP)

os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ============================================================
# RIPRODUCIBILITÀ
# ============================================================

random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


# ============================================================
# DATASET
# ============================================================

def make_reproducible_subset(dataset, max_samples, seed):
    if len(dataset) <= max_samples:
        return dataset

    generator = torch.Generator()
    generator.manual_seed(seed)

    indices = torch.randperm(
        len(dataset),
        generator=generator,
    )[:max_samples].tolist()

    return Subset(dataset, indices)


def build_folds(song_names, num_folds, seed):
    songs = list(song_names)

    rng = random.Random(seed)
    rng.shuffle(songs)

    return [
        songs[index::num_folds]
        for index in range(num_folds)
    ]


# ============================================================
# LOSS
# ============================================================

def compute_loss(
    note_logits,
    velocity,
    target,
    presence_loss_function,
    velocity_loss_weight,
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
        + velocity_loss_weight * velocity_loss
    )


# ============================================================
# VALIDATION
# ============================================================

def evaluate_model(model, dataloader):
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
        for batch in dataloader:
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

            for threshold in THRESHOLDS:
                predicted_positive = (
                    presence_probability > threshold
                )

                stats[threshold]["tp"] += (
                    predicted_positive & positive_mask
                ).sum().item()

                stats[threshold]["fp"] += (
                    predicted_positive & zero_mask
                ).sum().item()

                stats[threshold]["fn"] += (
                    (~predicted_positive) & positive_mask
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
        total_velocity_error / total_velocity_values
        if total_velocity_values > 0
        else 0.0
    )

    return best_result


# ============================================================
# RISULTATI PERSISTENTI
# ============================================================

def load_results():
    if not os.path.exists(RESULTS_PATH):
        return []

    with open(
        RESULTS_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def save_results(results):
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


def fold_already_completed(
    results,
    candidate_name,
    fold_index,
):
    return any(
        result["candidate"] == candidate_name
        and result["fold"] == fold_index
        for result in results
    )


# ============================================================
# SPLIT
# ============================================================

with open(
    SPLIT_PATH,
    "r",
    encoding="utf-8",
) as file:
    split_data = json.load(file)

development_songs = split_data["development_songs"]

folds = build_folds(
    development_songs,
    NUM_FOLDS,
    RANDOM_SEED,
)

results = load_results()


# ============================================================
# TRAINING
# ============================================================

global_start_time = time.time()

for candidate_index, candidate in enumerate(CANDIDATES):
    print()
    print("#" * 80)
    print(
        f"CANDIDATO {candidate_index + 1}/{len(CANDIDATES)}"
    )
    print(candidate)
    print("#" * 80)

    for validation_fold_index in range(NUM_FOLDS):

        if fold_already_completed(
            results,
            candidate["name"],
            validation_fold_index,
        ):
            print(
                f"{candidate['name']} fold "
                f"{validation_fold_index + 1}: già completato."
            )
            continue

        validation_songs = folds[
            validation_fold_index
        ]

        train_songs = []

        for fold_index in range(NUM_FOLDS):
            if fold_index != validation_fold_index:
                train_songs.extend(folds[fold_index])

        train_dataset = SparseMidiDataset(
            PROCESSED_DIR,
            allowed_songs=train_songs,
        )

        validation_dataset = SparseMidiDataset(
            PROCESSED_DIR,
            allowed_songs=validation_songs,
        )

        train_dataset = make_reproducible_subset(
            train_dataset,
            MAX_TRAIN_WINDOWS,
            seed=(
                RANDOM_SEED
                + validation_fold_index
            ),
        )

        validation_dataset = make_reproducible_subset(
            validation_dataset,
            MAX_VALIDATION_WINDOWS,
            seed=(
                RANDOM_SEED
                + 1000
                + validation_fold_index
            ),
        )

        print()
        print("=" * 80)
        print(
            f"{candidate['name']} | "
            f"Fold {validation_fold_index + 1}/{NUM_FOLDS}"
        )
        print(
            "Train windows:",
            len(train_dataset)
        )
        print(
            "Validation windows:",
            len(validation_dataset)
        )
        print("=" * 80)

        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=USE_AMP,
            persistent_workers=NUM_WORKERS > 0,
        )

        validation_loader = DataLoader(
            validation_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=USE_AMP,
            persistent_workers=NUM_WORKERS > 0,
        )

        model = MidiAutoencoder(
            **MODEL_CONFIG
        ).to(device)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=candidate["learning_rate"],
        )

        presence_loss_function = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(
                candidate["pos_weight"],
                device=device,
            )
        )

        scaler = torch.amp.GradScaler(
            device.type,
            enabled=USE_AMP,
        )

        best_f1 = -1.0
        best_epoch = -1
        best_result = None
        best_model_state = None

        epochs_without_improvement = 0

        fold_start_time = time.time()

        for epoch in range(MAX_EPOCHS):
            model.train()

            total_train_loss = 0.0

            for batch in train_loader:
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
                        note_logits=note_logits,
                        velocity=velocity,
                        target=batch,
                        presence_loss_function=(
                            presence_loss_function
                        ),
                        velocity_loss_weight=(
                            candidate[
                                "velocity_loss_weight"
                            ]
                        ),
                    )

                scaler.scale(loss).backward()

                scaler.step(optimizer)

                scaler.update()

                total_train_loss += loss.item()

            average_train_loss = (
                total_train_loss
                / len(train_loader)
            )

            validation_result = evaluate_model(
                model,
                validation_loader,
            )

            current_f1 = validation_result["f1"]

            elapsed_minutes = (
                time.time() - fold_start_time
            ) / 60

            print(
                f"Epoca {epoch + 1}/{MAX_EPOCHS} | "
                f"loss={average_train_loss:.5f} | "
                f"F1={current_f1:.4f} | "
                f"P={validation_result['precision']:.4f} | "
                f"R={validation_result['recall']:.4f} | "
                f"thr={validation_result['threshold']:.2f} | "
                f"MAE={validation_result['velocity_mae']:.4f} | "
                f"{elapsed_minutes:.1f} min"
            )

            if current_f1 > best_f1:
                best_f1 = current_f1
                best_epoch = epoch + 1
                best_result = validation_result

                best_model_state = copy.deepcopy(
                    model.state_dict()
                )

                epochs_without_improvement = 0

            else:
                epochs_without_improvement += 1

            if (
                epochs_without_improvement
                >= EARLY_STOPPING_PATIENCE
            ):
                print(
                    "Early stopping dopo "
                    f"{EARLY_STOPPING_PATIENCE} "
                    "epoche senza miglioramento."
                )
                break

        fold_minutes = (
            time.time() - fold_start_time
        ) / 60

        fold_result = {
            "candidate": candidate["name"],
            "candidate_params": candidate,
            "model_config": MODEL_CONFIG,
            "fold": validation_fold_index,
            "best_epoch": best_epoch,
            "training_minutes": fold_minutes,
            **best_result,
        }

        results.append(fold_result)

        save_results(results)

        # Conserviamo soltanto il best model del fold corrente.
        model_path = os.path.join(
            CHECKPOINT_DIR,
            (
                f"{candidate['name']}_"
                f"fold{validation_fold_index}.pth"
            ),
        )

        torch.save(
            best_model_state,
            model_path,
        )

        print("Fold completato.")
        print("Best epoch:", best_epoch)
        print("Best F1:", best_f1)
        print("Tempo fold:", f"{fold_minutes:.1f} min")

        del model
        del optimizer
        del scaler

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ============================================================
# RIEPILOGO
# ============================================================

print()
print("=" * 80)
print("RISULTATI CROSS-VALIDATION")
print("=" * 80)

summary = []

for candidate in CANDIDATES:
    candidate_results = [
        result
        for result in results
        if result["candidate"] == candidate["name"]
    ]

    if len(candidate_results) != NUM_FOLDS:
        print(
            candidate["name"],
            "non ancora completo:",
            len(candidate_results),
            "/",
            NUM_FOLDS,
        )
        continue

    f1_values = [
        result["f1"]
        for result in candidate_results
    ]

    precision_values = [
        result["precision"]
        for result in candidate_results
    ]

    recall_values = [
        result["recall"]
        for result in candidate_results
    ]

    mae_values = [
        result["velocity_mae"]
        for result in candidate_results
    ]

    threshold_values = [
        result["threshold"]
        for result in candidate_results
    ]

    epochs = [
        result["best_epoch"]
        for result in candidate_results
    ]

    candidate_summary = {
        "candidate": candidate["name"],
        "params": candidate,
        "mean_f1": statistics.mean(f1_values),
        "std_f1": statistics.stdev(f1_values),
        "mean_precision": statistics.mean(
            precision_values
        ),
        "mean_recall": statistics.mean(
            recall_values
        ),
        "mean_velocity_mae": statistics.mean(
            mae_values
        ),
        "mean_threshold": statistics.mean(
            threshold_values
        ),
        "mean_best_epoch": statistics.mean(epochs),
    }

    summary.append(candidate_summary)

summary.sort(
    key=lambda result: result["mean_f1"],
    reverse=True,
)

for position, result in enumerate(summary, start=1):
    print()
    print("-" * 80)
    print(
        f"POSIZIONE {position}: "
        f"{result['candidate']}"
    )
    print(
        f"F1 = "
        f"{result['mean_f1']:.4f} "
        f"± {result['std_f1']:.4f}"
    )
    print(
        "Precision:",
        f"{result['mean_precision']:.4f}"
    )
    print(
        "Recall:",
        f"{result['mean_recall']:.4f}"
    )
    print(
        "Velocity MAE:",
        f"{result['mean_velocity_mae']:.4f}"
    )
    print(
        "Threshold medio:",
        f"{result['mean_threshold']:.4f}"
    )
    print(
        "Best epoch media:",
        f"{result['mean_best_epoch']:.2f}"
    )

with open(
    "confirmation_summary.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(
        summary,
        file,
        indent=2,
    )

total_hours = (
    time.time() - global_start_time
) / 3600

print()
print("Tempo totale:", f"{total_hours:.2f} ore")
print(
    "Summary salvato in confirmation_summary.json"
)