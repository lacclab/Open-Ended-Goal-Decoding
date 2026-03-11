from pathlib import Path

import pandas as pd


def load_raw_data(
    data_path: Path, usecols: list[str] | None = None, **kwargs
) -> pd.DataFrame:
    format_used = ""
    # if the data_path ends with .feather we use feather format
    if data_path.suffix == ".feather":
        data = pd.read_feather(
            data_path,
            columns=[x if type(x) == str else str(x) for x in usecols],  # noqa: E721
            **kwargs,
        )
        return data

    try:
        data = pd.read_csv(
            data_path,
            encoding="utf-16",
            engine="pyarrow",
            usecols=usecols,
            **kwargs,
        )
        format_used = "pyarrow with utf-16"
    except UnicodeError:
        data = pd.read_csv(data_path, engine="pyarrow", usecols=usecols, **kwargs)
        format_used = "pyarrow"
    except ValueError:
        try:
            data = pd.read_csv(data_path, encoding="utf-16", usecols=usecols, **kwargs)
            format_used = "default engine with utf-16"
        except UnicodeError:
            data = pd.read_csv(data_path, usecols=usecols, **kwargs)
            format_used = "default engine"

    print(f"Loaded {len(data)} rows from {data_path} using {format_used}.")

    return data
