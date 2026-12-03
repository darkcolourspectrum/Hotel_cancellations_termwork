
from pathlib import Path

import pandas as pd

RAW_FILE = Path("data") / "raw" / "hotel_bookings.csv"


def load_raw(root: Path) -> pd.DataFrame:
    
    return pd.read_csv(root / RAW_FILE)


def select_hotel(df: pd.DataFrame, hotel: str = "City Hotel") -> pd.DataFrame:
    
    return df.loc[df["hotel"] == hotel].reset_index(drop=True)
