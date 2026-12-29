
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def explore_data(file_path):
    df = pd.read_csv(file_path)

    print("\n===== DATA EXPLORER =====")
    print("\nNumber of rows:", df.shape[0])
    print("Number of columns:", df.shape[1])

    print("\nColumn types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nSummary statistics:")
    print(df.describe(include="all"))

    # Create output directory
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    
      # Select numeric columns automatically
    numeric_df = df.select_dtypes(include="number")

    if numeric_df.empty:
        raise ValueError("The dataset has no numeric columns to visualize.")

    # Chart 1: Distribution of the first numeric column
    first_numeric = numeric_df.columns[0]

    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x=first_numeric, bins=10, kde=True)
    plt.title(f"Distribution of {first_numeric}")
    plt.xlabel(first_numeric)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_dir / "age_distribution.png")
    plt.close()

    # Chart 2: Correlation heatmap
    plt.figure(figsize=(12, 8))
    sns.heatmap(numeric_df.corr(), cmap="coolwarm", annot=True)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(output_dir / "correlation_heatmap.png")
    plt.close()

    # Chart 3: Average numeric value by category
    categorical_columns = df.select_dtypes(
        include=["object", "str", "category"]
    ).columns

    if len(categorical_columns) > 0:
        category_column = categorical_columns[0]

        plt.figure(figsize=(8, 5))
        sns.barplot(
            data=df,
            x=category_column,
            y=first_numeric,
            errorbar=None
        )
        plt.title(f"Average {first_numeric} by {category_column}")
        plt.xlabel(category_column)
        plt.ylabel(f"Average {first_numeric}")
        plt.xticks(rotation=30)
        plt.tight_layout()
        plt.savefig(output_dir / "salary_by_department.png")
        plt.close()
    else:
        print("No categorical columns available for the third chart.")

    print("\nCharts saved successfully in the outputs folder!")

def main():
    if len(sys.argv) < 2:
        print("Usage: uv run explore <csv_file>")
        sys.exit(1)

    explore_data(sys.argv[1])


if __name__ == "__main__":
    main()