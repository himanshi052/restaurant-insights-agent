import pandas as pd

df = pd.read_csv("zomato.csv")

# remove repeated restaurants
df = df.drop_duplicates(subset=["name", "address"])

# keep only useful columns
df = df[["name", "online_order", "book_table", "rate",
         "votes", "location", "rest_type", "cuisines",
         "approx_cost(for two people)"]]
df = df.rename(columns={"approx_cost(for two people)": "cost"})

# "4.1/5" becomes 4.1; "NEW" and "-" become empty
df["rate"] = pd.to_numeric(
    df["rate"].str.split("/").str[0], errors="coerce")

# "1,200" becomes 1200
df["cost"] = pd.to_numeric(
    df["cost"].str.replace(",", ""), errors="coerce")

# remove rows with missing values
df = df.dropna()

df.to_csv("clean_zomato.csv", index=False)
print(df.shape)
print(df.head())