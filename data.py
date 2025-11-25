import os
import requests
import pandas as pd


URL = (
    "https://dataverse.harvard.edu/api/access/datafile/"
    ":persistentId?persistentId=doi:10.7910/DVN/BOK1CF/MDQIPZ"
)


def download_raw_xlsx(dest_path: str):
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)

    print("Downloading dataset...")
    response = requests.get(URL)
    response.raise_for_status()

    with open(dest_path, "wb") as f:
        f.write(response.content)

    print(f"Downloaded file to {dest_path}")


def process_file(file_path: str):
    # -----------------------------
    # 1. Read all four sheets
    # -----------------------------
    df_house_r = pd.read_excel(file_path, sheet_name="112_House_Tweets(R)")
    df_house_d = pd.read_excel(file_path, sheet_name="112_House_Tweets(D)")
    df_senate_r = pd.read_excel(file_path, sheet_name="112_Senate_Tweets(R)")
    df_senate_d = pd.read_excel(file_path, sheet_name="112_Senate_Tweets(D)")

    # -----------------------------
    # 2. Process House (R + D)
    # -----------------------------
    house_r_long = (
        df_house_r.melt(var_name="member", value_name="post")
        .dropna()
        .assign(party="republican", organ="house")
    )

    house_d_long = (
        df_house_d.melt(var_name="member", value_name="post")
        .dropna()
        .assign(party="democrat", organ="house")
    )

    long_house = pd.concat([house_r_long, house_d_long], ignore_index=True)

    # -----------------------------
    # 3. Process Senate (R + D)
    # -----------------------------
    senate_r_long = (
        df_senate_r.melt(var_name="member", value_name="post")
        .dropna()
        .assign(party="republican", organ="senate")
    )

    senate_d_long = (
        df_senate_d.melt(var_name="member", value_name="post")
        .dropna()
        .assign(party="democrat", organ="senate")
    )

    long_senate = pd.concat([senate_r_long, senate_d_long], ignore_index=True)

    # -----------------------------
    # 4. Final combine + export
    # -----------------------------
    congress = pd.concat([long_house, long_senate], ignore_index=True)

    output_path = "./data/congress_complete.csv"
    congress.to_csv(output_path, index=False)

    print(f"Saved processed file to {output_path}")


def main():
    raw_path = "./data/raw.xlsx"

    if not os.path.exists(raw_path):
        download_raw_xlsx(raw_path)
    else:
        print("Raw file already exists. Skipping download.")

    process_file(raw_path)


if __name__ == "__main__":
    main()
