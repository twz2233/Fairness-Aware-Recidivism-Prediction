import numpy as np
import pandas as pd

def compute_reweighing_weights(y_train, race_train):
    """
    Kamiran & Calders reweighing:
    w(r, y) = P(r) * P(y) / P(r, y)

    Inputs can be pandas Series or numpy arrays.
    Returns: numpy array weights aligned with input order.
    """
    y = pd.Series(y_train).astype(int).reset_index(drop=True)
    r = pd.Series(race_train).astype(str).reset_index(drop=True)

    df = pd.DataFrame({"race": r, "y": y})

    # Marginals
    p_r = df["race"].value_counts(normalize=True)
    p_y = df["y"].value_counts(normalize=True)

    # Joint
    p_ry = df.groupby(["race", "y"]).size() / len(df)

    # Compute weights for each row
    weights = []
    for race_val, y_val in zip(df["race"], df["y"]):
        joint = p_ry.loc[(race_val, y_val)]
        w = (p_r.loc[race_val] * p_y.loc[y_val]) / joint
        weights.append(w)

    return np.array(weights, dtype=float)
