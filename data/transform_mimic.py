import pandas as pd

# =======================
# LOAD DATA
# =======================
patients = pd.read_csv("data/PATIENTS.csv")
labs = pd.read_csv("data/LABEVENTS.csv")
vitals = pd.read_csv("data/CHARTEVENTS.csv")

# =======================
# PATIENTS CLEANING
# =======================
patients_clean = patients.copy()

patients_clean["age"] = 2024 - pd.to_datetime(patients_clean["dob"]).dt.year
patients_clean = patients_clean.rename(columns={
    "subject_id": "patient_id"
})

patients_clean = patients_clean[[
    "patient_id",
    "gender",
    "age"
]]

# =======================
# LABS CLEANING
# =======================
labs_clean = labs.rename(columns={
    "subject_id": "patient_id",
    "valuenum": "value"
})

labs_clean = labs_clean[[
    "patient_id",
    "itemid",
    "value",
    "charttime"
]]

# =======================
# VITALS CLEANING
# =======================
vitals_clean = vitals.rename(columns={
    "subject_id": "patient_id",
    "valuenum": "value"
})

vitals_clean = vitals_clean[[
    "patient_id",
    "itemid",
    "value",
    "charttime"
]]

# =======================
# SAVE CLEAN DATA
# =======================
patients_clean.to_csv("data/clean_patients.csv", index=False)
labs_clean.to_csv("data/clean_labs.csv", index=False)
vitals_clean.to_csv("data/clean_vitals.csv", index=False)

print("✅ Data transformed successfully")