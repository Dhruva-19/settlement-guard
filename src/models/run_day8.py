"""Run with:  python -m src.models.run_day8   (SYNTHETIC data)"""
import pandas as pd

from src.models.capacity_day8 import daily_counts, summarise, gap_range

INPUT = "reports/test_scores_t2100.csv"
OUTPUT = "reports/capacity_t2100.csv"


def main():
    data = pd.read_csv(INPUT)
    table = []
    for percent in [5, 10, 20, 30]:
        days = daily_counts(data, percent)
        row = {"capacity_percent": percent}
        row.update(summarise(days))
        row["gap_low"], row["gap_high"] = gap_range(days)
        table.append(row)
    table = pd.DataFrame(table).round(3)
    table.to_csv(OUTPUT, index=False)
    print("SYNTHETIC data, test period, T 21:00 photo, open trades only")
    print(table.T.to_string(header=False))


if __name__ == "__main__":
    main()
