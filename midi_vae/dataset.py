from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from midi_vae.preprocessing import sparse_window_to_dense


class SparseMidiDataset(Dataset):
    def __init__(self, processed_dir, allowed_songs=None):
        self.processed_dir = Path(processed_dir)

        all_window_paths = sorted(
            self.processed_dir.rglob("window_*.npy")
        )

        # Se allowed_songs è None, usiamo tutte le canzoni.
        if allowed_songs is None:
            self.window_paths = all_window_paths
        else:
            # Convertiamo i percorsi relativi salvati nel JSON
            # in percorsi assoluti normalizzati.
            allowed_song_paths = {
                (self.processed_dir / song).resolve()
                for song in allowed_songs
            }

            self.window_paths = [
                path
                for path in all_window_paths
                if path.parent.resolve() in allowed_song_paths
            ]

    def __len__(self):
        return len(self.window_paths)

    def __getitem__(self, index):
        window_path = self.window_paths[index]

        sparse_events = np.load(window_path)

        dense_window = sparse_window_to_dense(sparse_events)

        dense_window = torch.from_numpy(dense_window)

        return dense_window