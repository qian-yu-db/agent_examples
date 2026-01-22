"""
Update parquet files from Excel files.
Converts Excel format (metrics as rows, years as columns) to parquet format
(Company, Year, metrics as columns).
"""

import pandas as pd
import re
import os


def parse_value(val):
    """Convert string values like '85.97B', '16.69M', '12.16%' to numeric."""
    if pd.isna(val) or val == '-' or val == 'None' or val is None:
        return None

    if isinstance(val, (int, float)):
        return float(val)

    val = str(val).strip()

    if val == '-' or val == '':
        return None

    # Handle percentages
    if '%' in val:
        try:
            return float(val.replace('%', '')) / 100
        except:
            return None

    # Handle B (billions) and M (millions)
    multiplier = 1
    if val.endswith('B'):
        multiplier = 1e9
        val = val[:-1]
    elif val.endswith('M'):
        multiplier = 1e6
        val = val[:-1]
    elif val.endswith('T'):
        multiplier = 1e12
        val = val[:-1]

    # Handle negative values
    val = val.replace(',', '')

    try:
        return float(val) * multiplier
    except:
        return None


def clean_column_name(name):
    """Convert row label to clean column name."""
    if pd.isna(name) or name == 'Unnamed: 0':
        return None

    # Replace special characters and spaces with underscores
    name = str(name).strip()
    name = re.sub(r'[^\w\s]', '', name)  # Remove special chars except spaces
    name = re.sub(r'\s+', '_', name)  # Replace spaces with underscores
    name = re.sub(r'_+', '_', name)  # Remove multiple underscores
    name = name.strip('_')

    return name


def excel_sheet_to_df(df, company_name):
    """Convert Excel sheet (metrics as rows) to normalized format (metrics as columns)."""
    # Get the first column (metric names) and year columns
    metric_col = df.columns[0]  # Usually 'Unnamed: 0'
    year_cols = [col for col in df.columns if col != metric_col]

    # Build a dictionary for each year
    records = []

    for year_col in year_cols:
        record = {
            'Company': company_name.upper(),
            'Year': int(year_col)
        }

        for _, row in df.iterrows():
            metric_name = clean_column_name(row[metric_col])
            if metric_name:
                value = parse_value(row[year_col])
                record[metric_name] = value

        record['Company_Year'] = f"{company_name.upper()}_{year_col}"
        records.append(record)

    return pd.DataFrame(records)


def update_parquet_from_xlsx(xlsx_path, parquet_path):
    """Update parquet file with data from all sheets in Excel file."""
    # Read existing parquet to get the column structure
    existing_df = pd.read_parquet(parquet_path)
    existing_columns = list(existing_df.columns)

    # Get list of companies already in parquet
    existing_companies = set(existing_df['Company'].unique())

    # Read all sheets from Excel
    xl = pd.ExcelFile(xlsx_path)

    all_dfs = [existing_df]

    for sheet_name in xl.sheet_names:
        company = sheet_name.upper()

        # Skip if already in parquet (only add new companies)
        if company in existing_companies:
            print(f"  Skipping {company} (already exists)")
            continue

        print(f"  Adding {company}")
        df = pd.read_excel(xl, sheet_name=sheet_name)
        new_df = excel_sheet_to_df(df, sheet_name)
        all_dfs.append(new_df)

    # Combine all dataframes
    combined_df = pd.concat(all_dfs, ignore_index=True)

    # Save to parquet
    combined_df.to_parquet(parquet_path, index=False)

    return combined_df


def main():
    base_dir = '/Users/q.yu/workspace/developments/agent_examples/data/financials'

    files = [
        ('balance_sheets.xlsx', 'balance_sheets.parquet'),
        ('income_statements.xlsx', 'income_statements.parquet'),
        ('cashflow.xlsx', 'cashflow.parquet')
    ]

    for xlsx_name, parquet_name in files:
        xlsx_path = os.path.join(base_dir, xlsx_name)
        parquet_path = os.path.join(base_dir, parquet_name)

        print(f"\nUpdating {parquet_name} from {xlsx_name}...")
        df = update_parquet_from_xlsx(xlsx_path, parquet_path)
        print(f"  Total records: {len(df)}")
        print(f"  Companies: {sorted(df['Company'].unique())}")


if __name__ == "__main__":
    main()
