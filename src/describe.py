
import pandas as pd


def column_overview(df: pd.DataFrame) -> pd.DataFrame:
    """Краткая карточка каждого столбца"""
    return pd.DataFrame({
        "тип": df.dtypes.astype(str),
        "уникальных": df.nunique(),
        "пропусков": df.isna().sum(),
        "пример": df.iloc[0],
    })


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Число и доля пропусков где они есть"""
    counts = df.isna().sum()
    result = pd.DataFrame({
        "пропусков": counts,
        "доля, %": counts / len(df) * 100,
    })
    return (result[result["пропусков"] > 0]
            .sort_values("пропусков", ascending=False))


def numeric_summary(df: pd.DataFrame,
                    exclude: list[str] | None = None) -> pd.DataFrame:
    """Расширенная сводка по числовым столбцам"""
    numbers = df.select_dtypes("number").drop(columns=exclude or [])
    summary = numbers.describe().T
    summary["median"] = numbers.median()
    summary["mode"] = numbers.mode().iloc[0]
    summary["IQR"] = summary["75%"] - summary["25%"]
    summary["skew"] = numbers.skew()
    summary["kurt"] = numbers.kurt()
    return summary


def categorical_summary(df: pd.DataFrame, top: int = 5) -> pd.DataFrame:
    """Для каждого нечислового столбца вывести число категорий и самое частое значение"""
    rows = {}
    for column in df.select_dtypes(exclude="number").columns:
        shares = df[column].value_counts(normalize=True, dropna=False)
        rows[column] = {
            "категорий": df[column].nunique(),
            "самые частые": ", ".join(
                f"{value} ({share:.1%})"
                for value, share in shares.head(top).items()
            ),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def target_rate_by(df: pd.DataFrame, by, target: str = "is_canceled"
                   ) -> pd.DataFrame:
    """Число строк и доля положительного класса целевой переменной
    в каждой группе"""
    return df.groupby(by)[target].agg(**{"броней": "count",
                                         "доля отмен": "mean"})


def compare_by_target(df: pd.DataFrame, target: str,
                      exclude: list[str] | None = None) -> pd.DataFrame:
    """Средние и медианы числовых признаков отдельно для каждого
    значения целевой переменной."""
    numbers = df.select_dtypes("number").drop(
        columns=[target, *(exclude or [])])
    table = numbers.groupby(df[target]).agg(["mean", "median"]).T
    return table.unstack()


def categorical_frequencies(df: pd.DataFrame) -> pd.DataFrame:
    """Число бронирований и доля каждой категории, включая пропуски."""
    tables = {}
    for column in df.select_dtypes(exclude="number"):
        counts = df[column].value_counts(dropna=False)
        tables[column] = pd.DataFrame({
            "броней": counts,
            "доля, %": counts / len(df) * 100,
        })
    return pd.concat(tables, names=["признак", "значение"])
