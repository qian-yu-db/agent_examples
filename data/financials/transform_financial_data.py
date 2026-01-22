#!/usr/bin/env python3
"""
Financial Statement Data Transformation Script

This script reads financial statement data (Balance Sheet, Income Statement, or Cash Flow)
from Excel files and transforms them into a structured format suitable for analysis,
then saves as Parquet files.

The script automatically detects all sheets (companies) in each Excel file, so it works
with any number of companies without requiring code changes.

Supported Statement Types:
- Balance Sheet (bs): Assets, liabilities, equity metrics
- Income Statement (ic): Revenue, expenses, profit metrics
- Cash Flow (cf): Cash flow from operations, investing, financing

Usage:
    python transform_financial_data.py --type bs  # Process balance sheet
    python transform_financial_data.py --type ic  # Process income statement
    python transform_financial_data.py --type cf  # Process cash flow
    python transform_financial_data.py --all      # Process all statement types
"""

import pandas as pd
import re
import argparse
from pathlib import Path


def extract_year(col_name):
    """
    Extract 4-digit year from column name.
    Examples: '2021' -> 2021, '2024-12-01 00:00:00' -> 2024
    """
    if isinstance(col_name, str):
        # Try to extract 4-digit year using regex
        match = re.search(r'(\d{4})', col_name)
        if match:
            return int(match.group(1))
    # If it's already an integer, return it
    if isinstance(col_name, int):
        return col_name
    # Try to convert to int
    try:
        return int(col_name)
    except (ValueError, TypeError):
        return col_name


def convert_to_numeric(value):
    """
    Convert string values with B (Billion) and M (Million) suffixes to numeric.

    Examples:
        '10.71B' -> 10,710,000,000
        '847.00M' -> 847,000,000
        '-' -> None
    """
    # Handle missing or empty values
    if pd.isna(value) or value == '-' or value == '':
        return None

    # If already numeric, return as float
    if isinstance(value, (int, float)):
        return float(value)

    value_str = str(value).strip()

    # Check for B (Billion) suffix
    if value_str.endswith('B'):
        try:
            return float(value_str[:-1]) * 1_000_000_000
        except ValueError:
            return None

    # Check for M (Million) suffix
    elif value_str.endswith('M'):
        try:
            return float(value_str[:-1]) * 1_000_000
        except ValueError:
            return None

    # Try to convert as-is (for values already numeric)
    try:
        return float(value_str)
    except ValueError:
        return None


def transform_financial_data(excel_path, statement_type):
    """
    Transform financial statement data from Excel to structured format.

    Args:
        excel_path: Path to the Excel file
        statement_type: Type of statement ('bs', 'ic', or 'cf')

    Returns:
        DataFrame with transformed and numeric data
    """
    print(f"\nProcessing {excel_path}...")

    # Load the Excel file
    excel_file = pd.ExcelFile(excel_path)
    print(f"Sheets in Excel file: {excel_file.sheet_names}")

    # List to store transformed data from all companies
    all_data = []

    # Dynamically get all sheet names (companies) from the Excel file
    companies = excel_file.sheet_names
    print(f"Found {len(companies)} companies: {companies}")

    # Process each company's sheet separately
    for company in companies:
        # Read the sheet for this company
        df = pd.read_excel(excel_path, sheet_name=company)

        # Set the first column (financial statement attributes) as index
        first_col = df.columns[0]
        df = df.set_index(first_col)

        # Transpose: rows become columns, columns become rows
        df_transposed = df.T

        # Extract year from the index (which were the original column names)
        df_transposed.index = df_transposed.index.map(extract_year)

        # Add company identifier as the first column
        df_transposed.insert(0, 'Company', company.upper())

        # Reset index to make year a regular column
        df_transposed = df_transposed.reset_index()
        df_transposed = df_transposed.rename(columns={'index': 'Year'})

        # Ensure Year is integer type
        df_transposed['Year'] = df_transposed['Year'].astype(int)

        # Create combined index: Company_Year (e.g., NVDA_2021)
        df_transposed['Company_Year'] = df_transposed['Company'] + '_' + df_transposed['Year'].astype(str)

        # Add to the list
        all_data.append(df_transposed)

    # Combine all companies into a single DataFrame
    combined_df = pd.concat(all_data, ignore_index=True)

    # Set Company_Year as the index for easy lookup
    combined_df = combined_df.set_index('Company_Year')

    print(f"Combined data shape: {combined_df.shape}")
    print(f"Index (Company_Year combinations): {combined_df.index.tolist()}")

    # Convert to numeric format
    print("\nConverting values to numeric format...")

    # Get all columns except Company and Year for conversion
    columns_to_convert = [col for col in combined_df.columns if col not in ['Company', 'Year']]

    # Apply conversion function to all financial statement attribute columns
    for col in columns_to_convert:
        combined_df[col] = combined_df[col].apply(convert_to_numeric)

    print(f"Conversion complete! Shape: {combined_df.shape}")

    # Display summary statistics for key metrics
    print_summary_statistics(combined_df, statement_type)

    return combined_df


def print_summary_statistics(df, statement_type):
    """Print summary statistics for key financial metrics."""

    # Define key metrics for each statement type
    key_metrics = {
        'bs': ['Total assets', 'Total equity', 'Long term debt', 'Total receivables'],
        'ic': ['Total revenue', 'Gross profit', 'Net income', 'Operating income'],
        'cf': ['Net cash from operating activities', 'Net cash from investing activities',
               'Net cash from financing activities', 'Free cash flow']
    }

    metrics = key_metrics.get(statement_type, [])
    available_metrics = []

    # Find available metrics (case-insensitive match)
    for metric in metrics:
        for col in df.columns:
            if metric.lower() in col.lower():
                available_metrics.append(col)
                break

    if available_metrics:
        print("\nSummary Statistics for Key Metrics:")
        print("=" * 60)
        summary = df[available_metrics].describe()
        print(summary.to_string())


def save_to_parquet(df, output_path):
    """
    Save DataFrame to Parquet file.

    Args:
        df: DataFrame to save
        output_path: Path for output Parquet file
    """
    # Reset index to include Company_Year as a column
    df_to_save = df.reset_index()

    # Clean column names: replace spaces and special characters with underscores
    df_to_save.columns = (
        df_to_save.columns
        .str.replace(' ', '_')
        .str.replace(',', '_')
        .str.replace('-', '_')
        .str.replace('(', '')
        .str.replace(')', '')
        .str.replace('__', '_')
        .str.strip('_')
    )

    # Reorganize columns: Company and Year first, then financial metrics, Company_Year last
    # Get all columns except Company, Year, and Company_Year
    metric_columns = [col for col in df_to_save.columns
                     if col not in ['Company', 'Year', 'Company_Year']]

    # Reorder columns: Company, Year, metrics, Company_Year
    ordered_columns = ['Company', 'Year'] + metric_columns + ['Company_Year']
    df_to_save = df_to_save[ordered_columns]

    # Save to Parquet
    df_to_save.to_parquet(output_path, index=False, engine='pyarrow')
    print(f"\nSaved to: {output_path}")
    print(f"  Rows: {len(df_to_save)}")
    print(f"  Columns: {len(df_to_save.columns)}")


def process_statement(statement_type, data_dir):
    """
    Process a single statement type.

    Args:
        statement_type: Type of statement ('bs', 'ic', or 'cf')
        data_dir: Directory containing Excel files
    """
    # Map statement types to file names and labels
    statement_config = {
        'bs': {
            'file': 'balance_sheets.xlsx',
            'output': 'balance_sheets.parquet',
            'label': 'Balance Sheet'
        },
        'ic': {
            'file': 'income_statements.xlsx',
            'output': 'income_statements.parquet',
            'label': 'Income Statement'
        },
        'cf': {
            'file': 'cashflow.xlsx',
            'output': 'cashflow.parquet',
            'label': 'Cash Flow Statement'
        }
    }

    if statement_type not in statement_config:
        raise ValueError(f"Invalid statement type: {statement_type}. Must be 'bs', 'ic', or 'cf'")

    config = statement_config[statement_type]
    excel_path = data_dir / config['file']
    output_path = data_dir / config['output']

    if not excel_path.exists():
        print(f"Error: File not found: {excel_path}")
        return False

    print(f"\n{'=' * 70}")
    print(f"Processing {config['label']}")
    print(f"{'=' * 70}")

    try:
        # Transform the data
        transformed_df = transform_financial_data(excel_path, statement_type)

        # Save to Parquet
        save_to_parquet(transformed_df, output_path)

        print(f"\n✓ Successfully processed {config['label']}")
        return True

    except Exception as e:
        print(f"\n✗ Error processing {config['label']}: {e}")
        return False


def main():
    """Main function to process financial statements."""

    parser = argparse.ArgumentParser(description='Transform financial statement data from Excel to Parquet')
    parser.add_argument('--type', choices=['bs', 'ic', 'cf'],
                       help='Statement type to process (bs=Balance Sheet, ic=Income Statement, cf=Cash Flow)')
    parser.add_argument('--all', action='store_true',
                       help='Process all statement types')
    parser.add_argument('--data-dir', type=str, default='.',
                       help='Directory containing Excel files (default: current directory)')

    args = parser.parse_args()

    # If no arguments provided, show help
    if not args.type and not args.all:
        parser.print_help()
        return

    # Set data directory
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"Error: Directory not found: {data_dir}")
        return

    # Process requested statement types
    if args.all:
        statement_types = ['bs', 'ic', 'cf']
    else:
        statement_types = [args.type]

    print(f"Data directory: {data_dir.absolute()}")

    # Process each statement type
    success_count = 0
    for stmt_type in statement_types:
        if process_statement(stmt_type, data_dir):
            success_count += 1

    # Summary
    print(f"\n{'=' * 70}")
    print(f"Processing Complete: {success_count}/{len(statement_types)} files processed successfully")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()