import pandas as pd

def load_and_filter(path="../data/compas.csv"):
    df = pd.read_csv(path)

    df = df[
        (df["days_b_screening_arrest"] >= -30) &
        (df["days_b_screening_arrest"] <= 30) &
        (df["is_recid"] != -1) &
        (df["c_charge_degree"] != "O") &
        (df["score_text"] != "N/A") &
        (df["race"].isin(["African-American", "Caucasian"]))
    ].copy()

    features = [
        "age",
        "priors_count",
        "juv_fel_count",
        "juv_misd_count",
        "juv_other_count",
        "c_charge_degree",
        "sex"
    ]

    X = df[features]
    y = df["two_year_recid"].astype(int)
    race = df["race"].astype(str)

    return X, y, race
