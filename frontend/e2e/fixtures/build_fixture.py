"""Build the deterministic E2E upload fixture.

The fixture is a 600-row synthetic training frame (seed 42) written with
CIC-IDS2017 column names so the browser test exercises the CIC-IDS2017
adapter end to end. It contains no real network data.

Run from the repository root:
    .venv/Scripts/python.exe frontend/e2e/fixtures/build_fixture.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "backend"))

from app.ml.synthetic import generate_training_dataset  # noqa: E402

OUT = Path(__file__).with_name("synthetic-cic-format.csv")
ROWS = 600
SEED = 42

# Representative destination port for each synthetic dest_port_category code,
# so the CIC adapter's port -> category conversion recovers the same code.
PORT_FOR_CATEGORY = {
    0: 7,        # other well-known
    1: 80,       # web
    2: 22,       # remote access
    3: 53,       # dns
    4: 25,       # mail
    5: 445,      # file transfer
    6: 3306,     # database
    7: 50000,    # registered / ephemeral
}


def main() -> None:
    df = generate_training_dataset(ROWS, seed=SEED)
    out = df.copy()
    out["Destination Port"] = out["dest_port_category"].round().astype(int).map(PORT_FOR_CATEGORY)
    cic = {
        "Destination Port": out["Destination Port"],
        "Flow Duration": out["flow_duration_ms"] * 1000.0,
        "Total Fwd Packets": out["fwd_packet_count"],
        "Total Backward Packets": out["bwd_packet_count"],
        "Total Length of Fwd Packets": out["fwd_byte_count"],
        "Total Length of Bwd Packets": out["bwd_byte_count"],
        "Fwd Packet Length Min": out["min_packet_length"],
        "Fwd Packet Length Max": out["max_packet_length"],
        "Packet Length Mean": out["avg_packet_length"],
        "Packet Length Std": out["packet_length_std"],
        "Flow Packets/s": out["packets_per_second"],
        "Flow Bytes/s": out["bytes_per_second"],
        "Flow IAT Mean": out["flow_iat_mean_ms"] * 1000.0,
        "Flow IAT Std": out["flow_iat_std_ms"] * 1000.0,
        "SYN Flag Count": out["syn_count"],
        "ACK Flag Count": out["ack_count"],
        "FIN Flag Count": out["fin_count"],
        "RST Flag Count": out["rst_count"],
        "Protocol": out["protocol"],
        "Label": out["Label"],
    }
    import pandas as pd

    pd.DataFrame(cic).to_csv(OUT, index=False)
    print(f"wrote {OUT} ({len(df)} rows)")


if __name__ == "__main__":
    main()
