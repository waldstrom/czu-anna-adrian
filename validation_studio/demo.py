"""Deterministic synthetic sensor recordings for learning the interface.

No observation or score generated here is research evidence.
"""
from __future__ import annotations

from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd


def create_demo(path: Path, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    classes = ["resting", "standing", "foraging", "grooming", "walking", "trotting", "running", "Other"]
    animals = ["001", "002", "deer-C", "deer-D", "deer-E", "deer-F", "NA"]
    rows = []
    start = datetime(2026, 1, 1, 8)
    # Each animal has two independently named sessions. Overlapping timestamps
    # are intentional: correct feature extraction must keep these animals apart.
    for index, animal in enumerate(animals):
        for session in range(2):
            offset = 0
            for label_index, label in enumerate(classes):
                count = 60 if label in {"running", "Other"} else 100
                t = np.arange(count) / 10.0
                frequency = .15 + label_index * .22
                amplitude = .025 + label_index * .045
                noise = rng.normal(0, .025, (count, 6))
                phase = index * .13 + session * .2
                for j in range(count):
                    wave = 2 * np.pi * frequency * t[j] + phase
                    rows.append({"animal_id": animal,
                        "timestamp": (start + timedelta(hours=session, seconds=(offset+j)/10)).isoformat(timespec="milliseconds"),
                        "session_id": f"session-{session+1}", "behavior": label,
                        "acc_x": .04*label_index + amplitude*np.sin(wave) + noise[j,0],
                        "acc_y": amplitude*np.cos(wave*1.1) + noise[j,1],
                        "acc_z": 1 + amplitude*np.sin(wave*.7) + noise[j,2],
                        "mag_x": 24 + 3*np.cos(wave*.1 + phase) + noise[j,3],
                        "mag_y": 13 + 2*np.sin(wave*.1 + phase) + noise[j,4],
                        "mag_z": 37 + .2*label_index + noise[j,5]})
                offset += count
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False, float_format="%.7f")
