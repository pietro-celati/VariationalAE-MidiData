import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import SparseMidiDataset
from model import MidiAutoencoder


DATASET_DIR = "data/processed"
BATCH_SIZE = 8
NUM_EPOCHS = 40
LEARNING_RATE = 1e-4
LATENT_SIZE = 1024
POS_WEIGHT = 20.0

CHECKPOINT_PATH = "checkpoint.pth"
MODEL_PATH = "autoencoder.pth"
SAVE_EVERY_BATCHES = 5000


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)


dataset = SparseMidiDataset(DATASET_DIR)
print("Numero esempi dataset:", len(dataset))

from torch.utils.data import Subset

MAX_SAMPLES = 1000000

if len(dataset) > MAX_SAMPLES:
    indices = torch.randperm(len(dataset))[:MAX_SAMPLES].tolist()
    dataset = Subset(dataset, indices)

print("Numero esempi usati:", len(dataset))

dataloader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2,
    pin_memory=True
)

print("Numero batch per epoca:", len(dataloader))
print("Batch size:", BATCH_SIZE)


model = MidiAutoencoder(latent_size=LATENT_SIZE).to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

bce_loss = nn.BCEWithLogitsLoss(
    pos_weight=torch.tensor(POS_WEIGHT, device=device)
)


def autoencoder_loss(note_logits, velocity, target):
    presence_target = (target > 0).float()

    presence_loss = bce_loss(note_logits, presence_target)

    positive_mask = target > 0

    if positive_mask.sum() > 0:
        velocity_loss = ((velocity[positive_mask] - target[positive_mask]) ** 2).mean()
    else:
        velocity_loss = torch.tensor(0.0, device=target.device)

    return presence_loss + velocity_loss


start_epoch = 0

if os.path.exists(CHECKPOINT_PATH):
    print("Checkpoint trovato. Riprendo da:", CHECKPOINT_PATH)

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)

    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    start_epoch = checkpoint["epoch"] + 1

    print("Riparto da epoca:", start_epoch + 1)


for epoch in range(start_epoch, NUM_EPOCHS):
    model.train()

    total_loss = 0.0
    start_time = time.time()

    for batch_idx, batch in enumerate(dataloader):
        batch = batch.to(device, non_blocking=True)

        note_logits, velocity = model(batch)

        loss = autoencoder_loss(note_logits, velocity, batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if batch_idx % 1000 == 0:
            elapsed = time.time() - start_time
            print(
                f"Epoch {epoch + 1}/{NUM_EPOCHS} "
                f"- Batch {batch_idx}/{len(dataloader)} "
                f"- Loss batch: {loss.item():.6f} "
                f"- Tempo: {elapsed / 60:.1f} min"
            )

        if batch_idx > 0 and batch_idx % SAVE_EVERY_BATCHES == 0:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                },
                CHECKPOINT_PATH
            )
            print("Checkpoint salvato:", CHECKPOINT_PATH)

    avg_loss = total_loss / len(dataloader)

    print(f"Epoch {epoch + 1}/{NUM_EPOCHS} - Loss media: {avg_loss:.6f}")

    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
        },
        CHECKPOINT_PATH
    )

    torch.save(model.state_dict(), MODEL_PATH)
    print("Modello salvato in:", MODEL_PATH)