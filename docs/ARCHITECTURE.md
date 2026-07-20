# MIDI VAE — Architecture

## 1. Scopo del progetto

Il progetto implementa una pipeline per:

1. leggere file MIDI;
2. convertirli in finestre tensoriali;
3. addestrare un autoencoder;
4. trasformarlo in un Variational Autoencoder;
5. ricostruire o generare nuove sequenze MIDI;
6. valutare quantitativamente e qualitativamente i risultati.

---

## 2. Pipeline generale

```text
File MIDI
    |
    v
Preprocessing
    |
    v
Finestre sparse .npy
    |
    v
SparseMidiDataset
    |
    v
Tensore denso [canali, pitch, tempo]
    |
    v
Autoencoder / VAE
    |
    v
Tensore ricostruito o generato
    |
    v
Conversione in MIDI
