import optuna


STUDY_NAME = "midi_autoencoder_screening_v2"
STORAGE_URL = "sqlite:///optuna_autoencoder_v2.db"


study = optuna.load_study(
    study_name=STUDY_NAME,
    storage=STORAGE_URL,
)


completed_trials = [
    trial
    for trial in study.trials
    if trial.state == optuna.trial.TrialState.COMPLETE
]


best_trials = sorted(
    completed_trials,
    key=lambda trial: trial.value,
    reverse=True,
)[:10]


print("Trial completati:", len(completed_trials))
print()


for position, trial in enumerate(best_trials, start=1):
    print("=" * 70)
    print(f"POSIZIONE {position}")
    print("Trial:", trial.number)
    print("F1:", trial.value)

    print("\nPARAMETRI")

    for name, value in trial.params.items():
        print(f"{name}: {value}")

    print("\nMETRICHE")

    for name, value in trial.user_attrs.items():
        if name.startswith("best_"):
            print(f"{name}: {value}")

    print()