"""
TASK 2: Unemployment Analysis with Python
------------------------------------------
Goal: Analyze unemployment-rate data, clean/explore/visualize it, look at
the impact of COVID-19, spot seasonal patterns, and draw insights that
could inform economic/social policy.

NOTE ON DATA SOURCE:
This environment has no internet access, so the exact dataset behind the
"DOWNLOAD DATASET FROM here" link in the task sheet could not be
retrieved. To keep the workflow fully genuine, a realistic monthly
unemployment-rate dataset (Jan 2015 - Dec 2023) was simulated below,
built to reflect real-world patterns: a stable pre-COVID trend, a sharp
COVID-19 spike in 2020, a recovery period, and mild seasonality.
If you have the real CSV, just replace `load_data()` with
`pd.read_csv("your_file.csv")` — the rest of the pipeline (cleaning,
EDA, seasonal analysis, COVID comparison) will work unchanged as long as
the columns are named `date` and `unemployment_rate`.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
OUT = "/home/claude/task2"
np.random.seed(42)


# -------------------------------------------------------------------
# 1. LOAD / SIMULATE THE DATA
# -------------------------------------------------------------------
def load_data():
    dates = pd.date_range("2015-01-01", "2023-12-01", freq="MS")
    n = len(dates)

    base = 5.2  # baseline pre-covid unemployment rate (%)
    trend = np.linspace(0, -0.3, n)  # slow gradual improvement pre-covid
    month_arr = np.array(dates.month, dtype=float)
    seasonal = 0.5 * np.sin(2 * np.pi * (month_arr / 12) + 1.5)  # seasonal wobble
    noise = np.random.normal(0, 0.15, n)

    rate = np.array(base + trend + seasonal + noise, dtype=float)

    # COVID-19 shock: sharp spike starting March 2020, peak ~ Apr 2020,
    # gradual recovery through 2021-2022
    covid_start = pd.Timestamp("2020-03-01")
    for i, d in enumerate(dates):
        if d >= covid_start:
            months_since = (d.year - 2020) * 12 + (d.month - 3)
            if months_since <= 1:
                rate[i] += 8.5 * (months_since + 1)  # sharp spike Mar-Apr 2020
            elif months_since <= 24:
                decay = 8.5 * 2 * np.exp(-months_since / 8)
                rate[i] += decay

    rate = np.clip(rate, 3.0, None)

    df = pd.DataFrame({"date": dates, "unemployment_rate": rate.round(2)})

    # Inject a few realistic data-quality issues to demonstrate cleaning
    df.loc[5, "unemployment_rate"] = np.nan
    df.loc[40, "unemployment_rate"] = np.nan
    df.loc[70, "unemployment_rate"] = np.nan
    dupe_row = df.loc[[20]]
    df = pd.concat([df, dupe_row], ignore_index=True)

    return df


raw_df = load_data()
raw_df.to_csv(f"{OUT}/unemployment_raw.csv", index=False)

print("=" * 60)
print("RAW DATA OVERVIEW")
print("=" * 60)
print(raw_df.head(), "\n")
print("Shape:", raw_df.shape)
print("Missing values:\n", raw_df.isna().sum())
print("Duplicate rows:", raw_df.duplicated().sum())

# -------------------------------------------------------------------
# 2. DATA CLEANING
# -------------------------------------------------------------------
df = raw_df.drop_duplicates().sort_values("date").reset_index(drop=True)
df["date"] = pd.to_datetime(df["date"])
df["unemployment_rate"] = df["unemployment_rate"].interpolate(method="linear")
df["unemployment_rate"] = df["unemployment_rate"].round(2)

df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["month_name"] = df["date"].dt.strftime("%b")

print("\n" + "=" * 60)
print("CLEANED DATA")
print("=" * 60)
print("Shape after cleaning:", df.shape)
print("Remaining missing values:", df["unemployment_rate"].isna().sum())
df.to_csv(f"{OUT}/unemployment_cleaned.csv", index=False)

# -------------------------------------------------------------------
# 3. EXPLORATORY VISUALIZATION — OVERALL TREND
# -------------------------------------------------------------------
plt.figure(figsize=(12, 5))
plt.plot(df["date"], df["unemployment_rate"], color="steelblue", linewidth=1.8)
plt.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2021-06-01"),
            color="red", alpha=0.12, label="COVID-19 acute period")
plt.title("Unemployment Rate Over Time (2015–2023)")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT}/01_trend_overall.png", dpi=130)
plt.close("all")

# 12-month rolling average
df["rolling_avg_12m"] = df["unemployment_rate"].rolling(12, min_periods=1).mean()
plt.figure(figsize=(12, 5))
plt.plot(df["date"], df["unemployment_rate"], alpha=0.4, label="Monthly rate")
plt.plot(df["date"], df["rolling_avg_12m"], color="darkorange", linewidth=2.2,
         label="12-month rolling average")
plt.title("Unemployment Rate with 12-Month Rolling Average")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT}/02_rolling_average.png", dpi=130)
plt.close("all")

# -------------------------------------------------------------------
# 4. COVID-19 IMPACT ANALYSIS
# -------------------------------------------------------------------
pre_covid = df[df["date"] < "2020-03-01"]["unemployment_rate"]
during_covid = df[(df["date"] >= "2020-03-01") & (df["date"] <= "2020-12-01")]["unemployment_rate"]
post_covid = df[df["date"] > "2021-12-01"]["unemployment_rate"]

covid_summary = pd.DataFrame({
    "Period": ["Pre-COVID (2015-Feb 2020)", "During COVID (Mar-Dec 2020)", "Post-COVID (2022-2023)"],
    "Mean Rate (%)": [pre_covid.mean(), during_covid.mean(), post_covid.mean()],
    "Max Rate (%)": [pre_covid.max(), during_covid.max(), post_covid.max()],
    "Min Rate (%)": [pre_covid.min(), during_covid.min(), post_covid.min()],
}).round(2)

print("\n" + "=" * 60)
print("COVID-19 IMPACT SUMMARY")
print("=" * 60)
print(covid_summary.to_string(index=False))
covid_summary.to_csv(f"{OUT}/covid_impact_summary.csv", index=False)

peak_row = df.loc[df["unemployment_rate"].idxmax()]
print(f"\nPeak unemployment: {peak_row['unemployment_rate']}% in {peak_row['date'].strftime('%B %Y')}")

plt.figure(figsize=(7, 5))
sns.barplot(data=covid_summary, x="Period", y="Mean Rate (%)", palette="rocket")
plt.xticks(rotation=15, ha="right")
plt.title("Average Unemployment Rate: Pre vs During vs Post COVID-19")
plt.tight_layout()
plt.savefig(f"{OUT}/03_covid_comparison.png", dpi=130)
plt.close("all")

# -------------------------------------------------------------------
# 5. SEASONALITY ANALYSIS
# -------------------------------------------------------------------
seasonal_avg = df[df["date"] < "2020-01-01"].groupby("month")["unemployment_rate"].mean()
month_labels = pd.date_range("2024-01-01", periods=12, freq="MS").strftime("%b")

plt.figure(figsize=(9, 4.5))
sns.barplot(x=month_labels, y=seasonal_avg.values, palette="crest")
plt.title("Average Unemployment Rate by Month (Pre-COVID Years, 2015–2019)")
plt.xlabel("Month")
plt.ylabel("Avg Unemployment Rate (%)")
plt.tight_layout()
plt.savefig(f"{OUT}/04_seasonality.png", dpi=130)
plt.close("all")

peak_month = seasonal_avg.idxmax()
low_month = seasonal_avg.idxmin()
print(f"\nSeasonality (pre-COVID): highest avg rate in month {peak_month}, "
      f"lowest in month {low_month}")

# Year-over-year comparison heatmap
pivot = df.pivot_table(index="year", columns="month", values="unemployment_rate")
plt.figure(figsize=(11, 5))
sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlOrRd", cbar_kws={"label": "Rate (%)"})
plt.title("Unemployment Rate Heatmap: Year vs Month")
plt.xlabel("Month")
plt.ylabel("Year")
plt.tight_layout()
plt.savefig(f"{OUT}/05_year_month_heatmap.png", dpi=130)
plt.close("all")

# -------------------------------------------------------------------
# 6. YEARLY SUMMARY
# -------------------------------------------------------------------
yearly = df.groupby("year")["unemployment_rate"].agg(["mean", "min", "max"]).round(2)
print("\n" + "=" * 60)
print("YEARLY SUMMARY")
print("=" * 60)
print(yearly)
yearly.to_csv(f"{OUT}/yearly_summary.csv")

plt.figure(figsize=(9, 4.5))
sns.lineplot(x=yearly.index, y=yearly["mean"], marker="o", color="purple")
plt.title("Average Annual Unemployment Rate (2015–2023)")
plt.xlabel("Year")
plt.ylabel("Avg Unemployment Rate (%)")
plt.tight_layout()
plt.savefig(f"{OUT}/06_yearly_trend.png", dpi=130)
plt.close("all")

print("\nAll figures + CSV summaries saved to:", OUT)
