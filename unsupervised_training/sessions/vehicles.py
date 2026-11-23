"""imei -> veh01, veh02, ... (the API never shows the IMEI).

The table (veiculos.csv) is shared with the supervised approach, so a car keeps its id across approaches and
runs. It is updated in the sessions step, before cleaning, so a vehicle that appears in new CSVs already has an
id when its accelerometer is scaled per vehicle.
"""

from pathlib import Path

import pandas as pd


def update_vehicle_registry(windows: pd.DataFrame, registry_csv: Path) -> dict[str, str]:
    """Known ids plus a new one for every new IMEI (in order of its first window); returns imei -> vehicle_id."""
    registry = (pd.read_csv(registry_csv, dtype=str) if registry_csv.exists()
                else pd.DataFrame(columns=["imei", "vehicle_id"]))
    known = set(registry["imei"])
    first_seen = windows.sort_values("inicio")["imei"].astype(str).unique()
    new_imeis = [imei for imei in first_seen if imei not in known]
    if new_imeis:
        new_ids = [f"veh{len(registry) + k + 1:02d}" for k in range(len(new_imeis))]
        registry = pd.concat([registry, pd.DataFrame({"imei": new_imeis, "vehicle_id": new_ids})], ignore_index=True)
        registry_csv.parent.mkdir(parents=True, exist_ok=True)
        registry.to_csv(registry_csv, index=False)
        print(f"new vehicles: {dict(zip(new_imeis, new_ids))}")
    return dict(zip(registry["imei"], registry["vehicle_id"]))
