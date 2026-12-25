import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("clean_zomato.csv")

# 1. Top 10 areas by number of restaurants
df["location"].value_counts().head(10).plot(kind="barh")
plt.title("Top 10 Areas")
plt.tight_layout()
plt.savefig("top_areas.png")
plt.close()

# 2. How ratings are spread
df["rate"].plot(kind="hist", bins=20)
plt.title("Rating Spread")
plt.xlabel("Rating")
plt.tight_layout()
plt.savefig("ratings.png")
plt.close()

# 3. Does higher cost mean higher rating?
df.plot(kind="scatter", x="cost", y="rate", alpha=0.2)
plt.title("Cost vs Rating")
plt.tight_layout()
plt.savefig("cost_vs_rating.png")
plt.close()

print("Charts saved!")