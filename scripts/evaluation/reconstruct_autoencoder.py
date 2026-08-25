import json
import random
from pathlib import Path

import numpy as np
import torch

from midi_vae.model import MidiAutoencoder
from midi_vae. preprocessing import sparse_window_to_dense
from midi_vae.midi_conversion import dense_tensor_to_midi


PROCESSED_DIR = Path("data/processed")
SPLIT_PATH = "song_split.json"

MODEL_PATH = "checkpoints/best_autoencoder.pth"

OUTPUT_DIR = Path("output")

RANDOM_SEED = 42


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ============================================================
# CARICAMENTO SPLIT
# ============================================================

with open(
    SPLIT_PATH,
    "r",
    encoding="utf-8",
) as file:
    split_data = json.load(file)


test_songs = split_data["test_songs"]


if len(test_songs) == 0:
    raise RuntimeError(
        "Il test set non contiene canzoni."
    )


# ============================================================
# SCELTA CANZONE TEST
# ============================================================

rng = random.Random(RANDOM_SEED)

#song_name = rng.choice(test_songs)
song_name = "U2/Beautiful_Day"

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
# CARICAMENTO MODELLO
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


model = MidiAutoencoder(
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


        note_logits, velocity = model(x)

        presence_probability = torch.sigmoid(
            note_logits
        )


        presence_windows.append(
            presence_probability[0].cpu()
        )

        velocity_windows.append(
            velocity[0].cpu()
        )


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
    full_presence.shape
)

print(
    "Shape velocity completa:",
    full_velocity.shape
)


# ============================================================
# MIDI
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
    f"{safe_song_name}_reconstructed.mid"
)


dense_tensor_to_midi(
    presence_probability=full_presence,
    velocity=full_velocity,
    output_path=str(output_path),
    threshold=threshold,
)


print()
print("Ricostruzione completata.")
print("Output:", output_path)
