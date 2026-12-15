import os
import pandas as pd

# Resolve dataset path from repo root or data/ subfolder
DATA_PATH = "telco.csv" if os.path.exists("telco.csv") else "data/telco.csv"


# AI-assisted helper: converts TotalCharges to numeric (blanks -> NaN) and drops missing rows
def load_and_clean_telco():
  df = pd.read_csv(DATA_PATH)
  df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
  df = df.dropna(subset=["TotalCharges"]).copy()
  df["ChurnFlag"] = (df["Churn"].str.strip() == "Yes").astype(int)
  return df


# Dataset availability and basic schema checks
def test_dataset_exists():
  assert os.path.exists(DATA_PATH)


def test_dataset_not_empty():
  df = pd.read_csv(DATA_PATH)
  assert len(df) > 1000


def test_expected_columns_present():
  df = pd.read_csv(DATA_PATH)
  expected = {"customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"}
  assert expected.issubset(df.columns)


def test_no_null_customer_id():
  df = pd.read_csv(DATA_PATH)
  assert df["customerID"].notna().all()


# Numeric and categorical value sanity checks
def test_tenure_non_negative():
  df = pd.read_csv(DATA_PATH)
  assert (df["tenure"] >= 0).all()


def test_monthly_charges_positive():
  df = pd.read_csv(DATA_PATH)
  assert (df["MonthlyCharges"] > 0).all()


def test_churn_values_valid():
  df = pd.read_csv(DATA_PATH)
  assert set(df["Churn"].dropna().unique()).issubset({"Yes", "No"})


# Cleaned dataset and target column checks
def test_total_charges_coerced_to_numeric():
  df = load_and_clean_telco()
  assert pd.api.types.is_numeric_dtype(df["TotalCharges"])


def test_no_missing_total_charges_after_cleaning():
  df = load_and_clean_telco()
  assert df["TotalCharges"].isna().sum() == 0


def test_churn_flag_binary():
  df = load_and_clean_telco()
  assert set(df["ChurnFlag"].unique()).issubset({0, 1})


def test_churn_rate_reasonable():
  df = load_and_clean_telco()
  rate = df["ChurnFlag"].mean()
  assert 0.05 < rate < 0.80


def test_contract_column_values():
  df = pd.read_csv(DATA_PATH)
  assert "Contract" in df.columns
  assert df["Contract"].notna().all()


def test_internet_service_column_exists():
  df = pd.read_csv(DATA_PATH)
  assert "InternetService" in df.columns


def test_payment_method_column_exists():
  df = pd.read_csv(DATA_PATH)
  assert "PaymentMethod" in df.columns


def test_cleaned_row_count_matches_expected():
  df = load_and_clean_telco()
  assert len(df) == 7032
