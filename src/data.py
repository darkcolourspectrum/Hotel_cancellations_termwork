from hashlib import sha256
from pathlib import Path

import pandas as pd

RAW_FILE = Path("data") / "raw" / "hotel_bookings.csv"


def load_raw(root: Path) -> pd.DataFrame:
    return pd.read_csv(root / RAW_FILE)


def select_hotel(df: pd.DataFrame, hotel: str = "City Hotel") -> pd.DataFrame:
    return df.loc[df["hotel"] == hotel].reset_index(drop=True)


def guest_count(df: pd.DataFrame) -> pd.Series:
    """Число гостей. При неизвестном составе результат остается пропуском."""
    return df["adults"] + df["children"] + df["babies"]


def night_count(df: pd.DataFrame) -> pd.Series:
    return df["stays_in_week_nights"] + df["stays_in_weekend_nights"]


def prepare_city_features(df: pd.DataFrame) -> pd.DataFrame:
    """Подготовить признаки после проверки строк и сохранить поля для анализа."""
    months = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ]
    month_numbers = {name: n for n, name in enumerate(months, start=1)}
    result = df.drop(columns=[
        "hotel", "assigned_room_type", "reservation_status", "reservation_status_date",
    ]).copy()
    result["has_agent"] = result["agent"].notna().astype(int)
    result["agent"] = result["agent"].astype("Int64")
    result["has_company"] = result.pop("company").notna().astype(int)
    result["children"] = result["children"].astype(int)
    result["total_guests"] = guest_count(result)
    result["total_nights"] = night_count(result)
    result["arrival_month"] = result["arrival_date_month"].map(month_numbers).astype(int)
    seasons = ["Winter", "Spring", "Summer", "Autumn"]
    result["season"] = (result["arrival_month"] % 12 // 3).map(dict(enumerate(seasons)))
    result["country"] = result["country"].fillna("Unknown")
    # Группировка для описательных графиков; исходная страна сохранена.
    counts = result["country"].value_counts()
    rare = (result["country"].map(counts) < 100) & result["country"].ne("Unknown")
    result["country_group_eda"] = result["country"].mask(rare, "Other")
    return result


def csv_fingerprint(path):
    """Контрольная сумма содержимого CSV с единым окончанием строк."""
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_model_data(directory):
    csv = directory / "city_hotel_clean.csv"
    expected = (directory / "stage4_source.sha256").read_text().strip()
    if csv_fingerprint(csv) != expected:
        raise ValueError("Исходный CSV изменился")
    frame = pd.read_csv(csv)
    split = pd.read_csv(directory / "stage4_split.csv")
    if not split.row_id.equals(frame.index.to_series(index=frame.index)):
        raise ValueError("Номера строк разбиения не совпадают с данными")
    if split.outer.isna().any() or set(split.outer) != {"development", "test"}:
        raise ValueError("Некорректные метки выборки")
    if split.group_id.isna().any() or split.groupby("group_id").outer.nunique().max() != 1:
        raise ValueError("Некорректное разбиение групп")
    return frame, split
