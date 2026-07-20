import json
import random
from pathlib import Path

import optuna
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from midi_vae.dataset import SparseMidiDataset
from midi_vae.model import MidiAutoencoder


# ============================================================
# SCREENING RAPIDO
# ============================================================

PROCESSED_DIR = "data/processed"
SPLIT_PATH = "song_split.json"

STUDY_NAME = "midi_autoencoder_screening_v2"
STORAGE_URL = "sqlite:///optuna_autoencoder_v2.db"

RANDOM_SEED = 42

# Numero di configurazioni da provare.
NUM_TRIALS = 100

# Budget piccolo per ciascun trial.
MAX_EPOCHS =8
EARLY_STOPPING_PATIENCE = 3

MAX_DEVELOPMENT_SONGS = 1000
MAX_TRAIN_WINDOWS = 5000
MAX_VALIDATION_WINDOWS = 1000

NUM_WORKERS = 2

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


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ============================================================
# RIPRODUCIBILITÀ
# ============================================================

random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


# ============================================================
# FUNZIONI DATASET
# ============================================================

def make_reproducible_subset(
    dataset,
    max_samples,
    seed,
):
    if len(dataset) <= max_samples:
        return dataset

    generator = torch.Generator()
    generator.manual_seed(seed)

    indices = torch.randperm(
        len(dataset),
        generator=generator,
    )[:max_samples].tolist()

    return Subset(dataset, indices)


def split_development_songs(
    development_songs,
    validation_fraction=0.20,
    seed=42,
):
    songs = list(development_songs)

    rng = random.Random(seed)
    rng.shuffle(songs)

    num_validation = max(
        1,
        round(len(songs) * validation_fraction),
    )

    validation_songs = songs[:num_validation]
    train_songs = songs[num_validation:]

    return train_songs, validation_songs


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

    total_loss = (
        presence_loss
        + velocity_loss_weight * velocity_loss
    )

    return total_loss


# ============================================================
# VALIDATION
# ============================================================

def evaluate_model(
    model,
    dataloader,
):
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

                tp = (
                    predicted_positive
                    & positive_mask
                ).sum().item()

                fp = (
                    predicted_positive
                    & zero_mask
                ).sum().item()

                fn = (
                    (~predicted_positive)
                    & positive_mask
                ).sum().item()

                stats[threshold]["tp"] += tp
                stats[threshold]["fp"] += fp
                stats[threshold]["fn"] += fn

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

    velocity_mae = (
        total_velocity_error
        / total_velocity_values
        if total_velocity_values > 0
        else 0.0
    )

    best_result["velocity_mae"] = velocity_mae

    return best_result


# ============================================================
# SPLIT FISSO PER LO SCREENING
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

# Usiamo sempre lo stesso sottoinsieme di canzoni.
rng = random.Random(RANDOM_SEED)
rng.shuffle(development_songs)

development_songs = development_songs[
    :MAX_DEVELOPMENT_SONGS
]

train_songs, validation_songs = (
    split_development_songs(
        development_songs,
        validation_fraction=0.20,
        seed=RANDOM_SEED,
    )
)

print("Canzoni train screening:", len(train_songs))
print(
    "Canzoni validation screening:",
    len(validation_songs),
)


# ============================================================
# DATASET FISSI
# ============================================================

full_train_dataset = SparseMidiDataset(
    PROCESSED_DIR,
    allowed_songs=train_songs,
)

full_validation_dataset = SparseMidiDataset(
    PROCESSED_DIR,
    allowed_songs=validation_songs,
)

train_dataset = make_reproducible_subset(
    full_train_dataset,
    MAX_TRAIN_WINDOWS,
    seed=RANDOM_SEED,
)

validation_dataset = make_reproducible_subset(
    full_validation_dataset,
    MAX_VALIDATION_WINDOWS,
    seed=RANDOM_SEED + 1,
)

print("Finestre train screening:", len(train_dataset))
print(
    "Finestre validation screening:",
    len(validation_dataset),
)


# ============================================================
# FUNZIONE OBIETTIVO OPTUNA
# ============================================================

def objective(trial):
    # --------------------------------------------------------
    # IPERPARAMETRI ARCHITETTURALI
    # --------------------------------------------------------

    num_downsampling_layers = trial.suggest_categorical(
        "num_downsampling_layers",
        [3, 4],
    )

    base_channels = trial.suggest_categorical(
        "base_channels",
        [16, 32, 64],
    )

    latent_size = trial.suggest_categorical(
        "latent_size",
        [256, 512, 1024, 2048],
    )

    kernel_size = trial.suggest_categorical(
        "kernel_size",
        [3, 5],
    )

    use_batch_norm = trial.suggest_categorical(
        "use_batch_norm",
        [False, True],
    )

    dropout = trial.suggest_categorical(
        "dropout",
        [0.0, 0.1, 0.2],
    )

    # --------------------------------------------------------
    # IPERPARAMETRI DI TRAINING
    # --------------------------------------------------------

    pos_weight = trial.suggest_float(
        "pos_weight",
        5.0,
        80.0,
        log=True,
    )

    learning_rate = trial.suggest_float(
        "learning_rate",
        2e-5,
        5e-4,
        log=True,
    )

    velocity_loss_weight = trial.suggest_float(
        "velocity_loss_weight",
        0.25,
        2.0,
        log=True,
    )

    batch_size = trial.suggest_categorical(
        "batch_size",
        [8, 16],
    )

    # --------------------------------------------------------
    # DATALOADER
    # --------------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    # --------------------------------------------------------
    # MODELLO
    # --------------------------------------------------------

    try:
        model = MidiAutoencoder(
            latent_size=latent_size,
            base_channels=base_channels,
            num_downsampling_layers=(
                num_downsampling_layers
            ),
            kernel_size=kernel_size,
            use_batch_norm=use_batch_norm,
            dropout=dropout,
        ).to(device)

    except RuntimeError as error:
        # Per esempio configurazione troppo grande.
        if "out of memory" in str(error).lower():
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            raise optuna.TrialPruned()

        raise

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    presence_loss_function = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            pos_weight,
            device=device,
        )
    )

    # --------------------------------------------------------
    # TRAINING + EARLY STOPPING + PRUNING
    # --------------------------------------------------------

    best_f1 = -1.0
    best_result = None

    epochs_without_improvement = 0

    for epoch in range(MAX_EPOCHS):
        model.train()

        total_train_loss = 0.0

        try:
            for batch in train_loader:
                batch = batch.to(
                    device,
                    non_blocking=True,
                )

                note_logits, velocity = model(batch)

                loss = compute_loss(
                    note_logits=note_logits,
                    velocity=velocity,
                    target=batch,
                    presence_loss_function=(
                        presence_loss_function
                    ),
                    velocity_loss_weight=(
                        velocity_loss_weight
                    ),
                )

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_train_loss += loss.item()

        except RuntimeError as error:
            if "out of memory" in str(error).lower():
                del model

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                raise optuna.TrialPruned()

            raise

        average_train_loss = (
            total_train_loss / len(train_loader)
        )

        validation_result = evaluate_model(
            model,
            validation_loader,
        )

        current_f1 = validation_result["f1"]

        # Salviamo metriche aggiuntive nel database.
        trial.set_user_attr(
            f"epoch_{epoch + 1}_precision",
            validation_result["precision"],
        )

        trial.set_user_attr(
            f"epoch_{epoch + 1}_recall",
            validation_result["recall"],
        )

        trial.set_user_attr(
            f"epoch_{epoch + 1}_threshold",
            validation_result["threshold"],
        )

        trial.set_user_attr(
            f"epoch_{epoch + 1}_velocity_mae",
            validation_result["velocity_mae"],
        )

        print(
            f"Trial {trial.number} | "
            f"Epoca {epoch + 1}/{MAX_EPOCHS} | "
            f"loss={average_train_loss:.4f} | "
            f"F1={current_f1:.4f} | "
            f"P={validation_result['precision']:.4f} | "
            f"R={validation_result['recall']:.4f} | "
            f"thr={validation_result['threshold']:.2f}"
        )

        if current_f1 > best_f1:
            best_f1 = current_f1
            best_result = validation_result
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        # Comunichiamo a Optuna il risultato intermedio.
        trial.report(current_f1, step=epoch)

        # Optuna può fermare il trial se è chiaramente scarso.
        if trial.should_prune():
            del model

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            raise optuna.TrialPruned()

        if (
            epochs_without_improvement
            >= EARLY_STOPPING_PATIENCE
        ):
            break

    # Informazioni finali del trial.
    trial.set_user_attr(
        "best_threshold",
        best_result["threshold"],
    )

    trial.set_user_attr(
        "best_precision",
        best_result["precision"],
    )

    trial.set_user_attr(
        "best_recall",
        best_result["recall"],
    )

    trial.set_user_attr(
        "best_velocity_mae",
        best_result["velocity_mae"],
    )

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return best_f1


# ============================================================
# STUDIO OPTUNA
# ============================================================

sampler = optuna.samplers.TPESampler(
    seed=RANDOM_SEED,
    n_startup_trials=20,
)

pruner = optuna.pruners.MedianPruner(
    n_startup_trials=10,
    n_warmup_steps=1,
    interval_steps=1,
)

study = optuna.create_study(
    study_name=STUDY_NAME,
    storage=STORAGE_URL,
    direction="maximize",
    sampler=sampler,
    pruner=pruner,
    load_if_exists=True,
)

study.optimize(
    objective,
    n_trials=NUM_TRIALS,
    gc_after_trial=True,
)


# ============================================================
# RISULTATI
# ============================================================

best_trial = study.best_trial

print()
print("=" * 70)
print("MIGLIORE TRIAL DELLO SCREENING")
print("=" * 70)

print("Trial:", best_trial.number)
print("F1:", best_trial.value)
print("Parametri:")

for name, value in best_trial.params.items():
    print(f"  {name}: {value}")

print("Metriche:")

for name, value in best_trial.user_attrs.items():
    if name.startswith("best_"):
        print(f"  {name}: {value}")


best_result = {
    "trial_number": best_trial.number,
    "f1": best_trial.value,
    "params": best_trial.params,
    "metrics": {
        key: value
        for key, value in best_trial.user_attrs.items()
        if key.startswith("best_")
    },
}

with open(
    "optuna_best_screening.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(
        best_result,
        file,
        indent=2,
    )

print()
print(
    "Miglior risultato salvato in "
    "optuna_best_screening.json"
)
print(
    "Studio completo salvato in "
    "optuna_autoencoder.db"
)