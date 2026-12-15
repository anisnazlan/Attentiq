import pandas as pd

for f in ["predictions.csv", "shap_students.csv"]:
    df = pd.read_csv(f, dtype={"student_id": str})
    ids = df["student_id"].astype(str).str.strip()
    drop = ids.str.startswith(("Q", "#", "D", "F", "Z"))
    print(f, "- total:", len(df), "| will remove:", int(drop.sum()))
    print("  examples removed:", ids[drop].head(5).tolist())
    print("  examples kept:   ", ids[~drop].head(5).tolist())
    df[~drop].to_csv(f, index=False)
    
    