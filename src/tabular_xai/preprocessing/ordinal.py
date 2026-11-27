"""Map declared ordinal levels to integer ranks before mode imputation."""
import numpy as np
import pandas as pd


def encode_ordinals(frame, levels):
    result = pd.DataFrame(index=frame.index)
    for name, order in levels.items():
        values = frame[name]
        if not values.dropna().isin(order).all():
            raise ValueError(f'Undeclared ordinal level in {name}')
        result[name] = values.map({v: i for i, v in enumerate(order)}).astype(float)
    return result
