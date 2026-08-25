import json
from pathlib import Path

import numpy as np
import torch

from midi_vae.vae_model import MidiVAE
from midi_vae. preprocessing import sparse_window_to_dense
from midi_vae.midi_conversion import dense_tensor_to_midi


# ============================================================
# CONFIGURAZIONE
# ============================================================

PROCESSED_DIR = Path("data/processed")
SPLIT_PATH = "song_split.json"

MODEL_PATH = "checkpoints/best_vae.pth"

OUTPUT_DIR = Path("output")

# Deve coincidere esattamente con il nome nello split.
SONG_NAME = "U2/Beautiful_Day"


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
# CONTROLLO TEST SET
# ============================================================

with open(
    SPLIT_PATH,
    "r",
    encoding="utf-8",
) as file:
    split_data = json.load(file)


test_songs = split_data["test_songs"]


if SONG_NAME not in test_songs:
    raise RuntimeError(
        f"La canzone {SONG_NAME} non appartiene al test set."
    )


song_name = SONG_NAME

song_dir = PROCESSED_DIR / song_name


print()
print("Canzone test scelta:")
print(song_name)


window_paths = sorted(
    song_dir.glob("window_*.npy")
)


if len(window_paths) == 0:
    raise RuntimeError(
        f"Nessuna finestra trovata in {song_dir}"
    )


print("Numero finestre:", len(window_paths))


# ============================================================
# CARICAMENTO CHECKPOINT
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

print("Threshold validation:", threshold)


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
# RICOSTRUZIONE DELLE FINESTRE
# ============================================================

presence_windows = []
velocity_windows = []

mu_sum = 0.0
mu_squared_sum = 0.0
mu_values = 0

logvar_sum = 0.0
logvar_squared_sum = 0.0
logvar_values = 0


with torch.no_grad():

    for window_index, window_path in enumerate(
        window_paths
    ):

        sparse_events = np.load(window_path)

        dense_window = sparse_window_to_dense(
            sparse_events
        )

        x = torch.from_numpy(
            dense_window
        ).unsqueeze(0).to(device)


        with torch.autocast(
            device_type=device.type,
            enabled=USE_AMP,
        ):

            mu, logvar = model.encode(x)

            # Ricostruzione deterministica:
            # usiamo il centro della distribuzione.
            note_logits, velocity = model.decode(
                mu
            )


        presence_probability = torch.sigmoid(
            note_logits
        )


        presence_windows.append(
            presence_probability[0]
            .float()
            .cpu()
        )

        velocity_windows.append(
            velocity[0]
            .float()
            .cpu()
        )


        mu_float = mu.float()
        logvar_float = logvar.float()


        mu_sum += mu_float.sum().item()
        mu_squared_sum += (
            mu_float.pow(2).sum().item()
        )
        mu_values += mu_float.numel()


        logvar_sum += logvar_float.sum().item()
        logvar_squared_sum += (
            logvar_float.pow(2).sum().item()
        )
        logvar_values += logvar_float.numel()


        if window_index % 10 == 0:
            print(
                f"Finestra "
                f"{window_index + 1}/"
                f"{len(window_paths)}"
            )


# ============================================================
# CONCATENAZIONE TEMPORALE
# ============================================================

full_presence = torch.cat(
    presence_windows,
    dim=2,
)


full_velocity = torch.cat(
    velocity_windows,
    dim=2,
)


print()
print(
    "Shape presence completa:",
    full_presence.shape,
)

print(
    "Shape velocity completa:",
    full_velocity.shape,
)


# ============================================================
# STATISTICHE LATENT DELLA CANZONE
# ============================================================

mu_mean = mu_sum / mu_values

mu_variance = (
    mu_squared_sum / mu_values
    - mu_mean ** 2
)

mu_variance = max(
    mu_variance,
    0.0,
)

mu_std = mu_variance ** 0.5


logvar_mean = (
    logvar_sum / logvar_values
)

logvar_variance = (
    logvar_squared_sum / logvar_values
    - logvar_mean ** 2
)

logvar_variance = max(
    logvar_variance,
    0.0,
)

logvar_std = logvar_variance ** 0.5


print()
print("Statistiche latent della canzone:")

print("Mu mean:", mu_mean)
print("Mu std:", mu_std)

print("Logvar mean:", logvar_mean)
print("Logvar std:", logvar_std)


# ============================================================
# CONVERSIONE MIDI
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


safe_song_name = (
    song_name
    .replace("/", "__")
    .replace("\\", "__")
)


output_path = OUTPUT_DIR / (
    f"{safe_song_name}_vae_reconstructed.mid"
)


dense_tensor_to_midi(
    presence_probability=full_presence,
    velocity=full_velocity,
    output_path=str(output_path),
    threshold=threshold,
)


print()
print("Ricostruzione VAE completata.")
print("Output:", output_path)
