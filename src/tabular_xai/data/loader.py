"""Read local tabular files without changing their values."""
import csv
import hashlib
from pathlib import Path
import pandas as pd

class DataError(ValueError):
    """Invalid dataset or schema."""

def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def load_dataset(path, *, sep=',', encoding='utf-8-sig'):
    path = Path(path)
    if not path.is_file():
        raise DataError('Dataset file does not exist')
    if not isinstance(sep, str) or len(sep) != 1:
        raise DataError('CSV separator must be one character')
    if path.suffix.lower() == '.csv':
        with path.open(encoding=encoding, newline='') as stream:
            header = next(csv.reader(stream, delimiter=sep), [])
        if not header or any(not x.strip() for x in header) or len(set(header)) != len(header):
            raise DataError('CSV header contains empty or duplicate column names')
        frame = pd.read_csv(path, sep=sep, encoding=encoding)
    elif path.suffix.lower() == '.parquet':
        frame = pd.read_parquet(path)
    else:
        raise DataError('Expected CSV or Parquet')
    if frame.empty or not frame.columns.is_unique or any(not isinstance(x,str) or not x.strip() for x in frame.columns):
        raise DataError('Dataset must have rows and unique nonempty string column names')
    return frame
