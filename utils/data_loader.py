from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler


@dataclass
class PreparedData:
    frame: pd.DataFrame
    features: pd.DataFrame
    scaled_features: pd.DataFrame


def load_and_prepare_data(csv_path: str | Path, max_rows: int | None = 5000) -> PreparedData:
    """Load a CSV file, keep numeric features, and standardize them."""
    data_path = Path(csv_path)
    frame = pd.read_csv(data_path)

    if max_rows is not None and len(frame) > max_rows:
        frame = frame.sample(n=max_rows, random_state=42).reset_index(drop=True)

    numeric = frame.select_dtypes(include=["number"]).copy()
    numeric = numeric.dropna(axis=0)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(numeric)
    scaled_features = pd.DataFrame(scaled, columns=numeric.columns)

    return PreparedData(frame=frame.loc[numeric.index].reset_index(drop=True), features=numeric, scaled_features=scaled_features)
