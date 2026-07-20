import json
import random
from pathlib import Path


PROCESSED_DIR = Path("data/processed")
OUTPUT_PATH = Path("song_split.json")

TEST_FRACTION = 0.10
RANDOM_SEED = 42


# Cerchiamo tutte le cartelle che contengono almeno una finestra.
song_directories = sorted({
    window_path.parent
    for window_path in PROCESSED_DIR.rglob("window_*.npy")
})

if len(song_directories) < 10:
    raise RuntimeError(
        f"Trovate soltanto {len(song_directories)} canzoni. "
        "Sono troppo poche per creare uno split affidabile."
    )


# Salviamo percorsi relativi rispetto a data/processed,
# così il JSON rimane portabile.
relative_song_directories = [
    str(song_dir.relative_to(PROCESSED_DIR))
    for song_dir in song_directories
]


rng = random.Random(RANDOM_SEED)
rng.shuffle(relative_song_directories)


num_test_songs = max(
    1,
    round(len(relative_song_directories) * TEST_FRACTION)
)

test_songs = relative_song_directories[:num_test_songs]
development_songs = relative_song_directories[num_test_songs:]


split = {
    "random_seed": RANDOM_SEED,
    "test_fraction": TEST_FRACTION,
    "development_songs": development_songs,
    "test_songs": test_songs,
}


with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
    json.dump(split, file, indent=2)


print("Canzoni totali:", len(relative_song_directories))
print("Canzoni development:", len(development_songs))
print("Canzoni test:", len(test_songs))
print("Split salvato in:", OUTPUT_PATH)