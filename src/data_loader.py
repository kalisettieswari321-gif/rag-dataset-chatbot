"""Load, inspect, and clean the college FAQ dataset."""

from pathlib import Path

import pandas as pd

# These four columns must be present in the CSV.
REQUIRED_COLUMNS = ["id", "category", "question", "answer"]


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load the FAQ CSV and check that the required columns exist.

    Args:
        csv_path: Path to the college FAQ CSV file.

    Returns:
        The dataset as a DataFrame.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file cannot be read as UTF-8, cannot be parsed,
            or is missing one or more required columns.
    """
    path = Path(csv_path)

    # Stop early with a clear error when the file is missing.
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    try:
        dataset = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"Could not read the dataset as UTF-8: {path}") from error
    except pd.errors.ParserError as error:
        raise ValueError(f"Could not parse the CSV file: {path}") from error

    missing_columns = [
        column for column in REQUIRED_COLUMNS if column not in dataset.columns
    ]
    if missing_columns:
        missing_list = ", ".join(missing_columns)
        expected_list = ", ".join(REQUIRED_COLUMNS)
        raise ValueError(
            "The dataset is missing required columns: "
            f"{missing_list}. Expected columns are {expected_list}."
        )

    return dataset


def inspect_dataset(df: pd.DataFrame) -> None:
    """Print a short summary of the dataset.

    Args:
        df: FAQ dataset to inspect.
    """
    print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Columns: {list(df.columns)}")

    print("Missing values per column:")
    missing_counts = df.isna().sum()
    for column, count in missing_counts.items():
        print(f"  {column}: {int(count)}")

    duplicate_rows = int(df.duplicated().sum())
    print(f"Duplicate rows: {duplicate_rows}")

    # Compare questions without caring about capital letters.
    questions = df["question"].fillna("").astype(str).str.strip().str.lower()
    duplicate_questions = int(questions.duplicated().sum())
    print(f"Duplicate questions (case-insensitive): {duplicate_questions}")

    print("Three sample records:")
    for _, row in df.head(3).iterrows():
        print(f"  id={row['id']} | category={row['category']}")
        print(f"  Q: {row['question']}")
        print(f"  A: {row['answer']}")


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of the dataset.

    The original DataFrame is left unchanged. Original ID values are kept.

    Args:
        df: FAQ dataset to clean.

    Returns:
        A new DataFrame with blank rows removed, duplicate questions removed,
        and a fresh index.
    """
    # Work on a copy so the caller's DataFrame stays as it was.
    cleaned = df.copy()
    text_columns = ["category", "question", "answer"]

    for column in text_columns:
        # Remove extra spaces at the start and end of each text value.
        cleaned[column] = cleaned[column].map(
            lambda value: value.strip() if isinstance(value, str) else value
        )
        # Treat a blank string as missing data.
        cleaned[column] = cleaned[column].replace("", pd.NA)

    # Drop rows that have no question or no answer.
    cleaned = cleaned.dropna(subset=["question", "answer"])

    # Keep the first copy when two questions match, ignoring letter case.
    question_key = cleaned["question"].astype(str).str.lower()
    cleaned = cleaned.loc[~question_key.duplicated(keep="first")].copy()

    # Renumber the index only. Do not change the id column.
    cleaned = cleaned.reset_index(drop=True)
    return cleaned


if __name__ == "__main__":
    # The CSV lives in data/ at the project root, one level above src/.
    project_root = Path(__file__).resolve().parent.parent
    csv_path = project_root / "data" / "college_faq.csv"

    print("Original dataset")
    original_dataset = load_dataset(csv_path)
    inspect_dataset(original_dataset)

    print()
    print("Cleaned dataset")
    cleaned_dataset = clean_dataset(original_dataset)
    inspect_dataset(cleaned_dataset)

    removed_count = len(original_dataset) - len(cleaned_dataset)
    print()
    print(f"Records removed: {removed_count}")
