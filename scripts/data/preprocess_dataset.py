import os

from midi_vae.preprocessing import preprocess_midi


RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"


for root, dirs, files in os.walk(RAW_DIR):

    for filename in files:

        if not filename.lower().endswith((".mid", ".midi")):
            continue

        midi_path = os.path.join(root, filename)

        relative_path = os.path.relpath(root, RAW_DIR)

        song_name = os.path.splitext(filename)[0]

        output_dir = os.path.join(
            PROCESSED_DIR,
            relative_path,
            song_name
        )

        print("Preprocessing:", midi_path)

        try:
            stats = preprocess_midi(
                midi_path=midi_path,
                output_dir=output_dir
            )

            print("Durata:", stats["duration"])
            print("Frame totali:", stats["num_frames"])
            print("Finestre salvate:", stats["num_windows"])
            print("Eventi salvati:", stats["total_events"])
            print("Collisioni:", stats["collisions"])
            print("Output:", output_dir)
            print()

        except Exception as e:
            print("ERRORE:", midi_path)
            print(e)
            print()