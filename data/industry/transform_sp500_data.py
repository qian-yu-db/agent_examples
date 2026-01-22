#!/usr/bin/env python3
"""
SP500 Company Entities Data Transformation Script

This script reads SP500 company entities data from CSV and transforms it into a
structured format suitable for Spark DataFrame ingestion, then saves as Parquet files.

The script handles:
- Data type conversions (dates, numeric values)
- Text cleaning (removing special characters, standardizing formats)
- Geographic data parsing
- Missing value handling
- Creation of additional derived columns for analysis

Usage:
    python transform_sp500_data.py                    # Process with default paths
    python transform_sp500_data.py --input custom.csv # Use custom input file
    python transform_sp500_data.py --format json      # Output as JSON instead of Parquet
"""

import pandas as pd
import re
import argparse
from pathlib import Path
from datetime import datetime
import numpy as np


def clean_text(value):
    """
    Clean text values by removing extra spaces and handling special cases.

    Args:
        value: Text value to clean

    Returns:
        Cleaned text string or None for missing values
    """
    if pd.isna(value) or value == 'none' or value == '':
        return None

    # Convert to string and strip whitespace
    cleaned = str(value).strip()

    # Remove quotes if present
    cleaned = cleaned.strip('"').strip("'")

    return cleaned if cleaned else None


def parse_location(location):
    """
    Parse headquarters location into city, state, and country.

    Examples:
        "San Francisco, California" -> ("San Francisco", "California", "USA")
        "Dublin, Ireland" -> ("Dublin", None, "Ireland")
        "London, United Kingdom" -> ("London", None, "United Kingdom")
    """
    if pd.isna(location) or location == 'none':
        return None, None, None

    location = clean_text(location)
    if not location:
        return None, None, None

    parts = location.split(',')
    parts = [p.strip() for p in parts]

    # Default country for US locations
    us_states = {
        'Alabama', 'Alaska', 'Arizona', 'Arkansas', 'California', 'Colorado',
        'Connecticut', 'Delaware', 'Florida', 'Georgia', 'Hawaii', 'Idaho',
        'Illinois', 'Indiana', 'Iowa', 'Kansas', 'Kentucky', 'Louisiana',
        'Maine', 'Maryland', 'Massachusetts', 'Michigan', 'Minnesota',
        'Mississippi', 'Missouri', 'Montana', 'Nebraska', 'Nevada',
        'New Hampshire', 'New Jersey', 'New Mexico', 'New York',
        'North Carolina', 'North Dakota', 'Ohio', 'Oklahoma', 'Oregon',
        'Pennsylvania', 'Rhode Island', 'South Carolina', 'South Dakota',
        'Tennessee', 'Texas', 'Utah', 'Vermont', 'Virginia', 'Washington',
        'West Virginia', 'Wisconsin', 'Wyoming'
    }

    if len(parts) == 2:
        city = parts[0]
        state_or_country = parts[1]

        # Check if it's a US state
        if state_or_country in us_states:
            return city, state_or_country, 'USA'
        else:
            # It's a country (e.g., "Dublin, Ireland")
            return city, None, state_or_country

    elif len(parts) == 3:
        # Full format: city, state, country
        return parts[0], parts[1], parts[2]

    else:
        # Unexpected format, return as-is
        return location, None, None


def parse_date(date_str):
    """
    Parse date string to date object (without time).

    Handles formats like:
        "2021-03-04" -> date object
        "1957-03-04" -> date object
    """
    if pd.isna(date_str) or date_str == '':
        return None

    try:
        # Parse to datetime first, then extract just the date part
        dt = pd.to_datetime(date_str)
        return dt.date() if pd.notna(dt) else None
    except:
        return None


def parse_founded_year(founded_str):
    """
    Extract founded year from various formats.

    Examples:
        "1902" -> 1902
        "2013 (1888)" -> 2013 (with original_year = 1888)
        "2020 (1915, United Technologies spinoff)" -> 2020
    """
    if pd.isna(founded_str) or founded_str == '':
        return None, None

    founded_str = str(founded_str).strip()

    # Match patterns like "2013 (1888)" or complex ones
    match = re.match(r'(\d{4})\s*\((.*?)\)', founded_str)
    if match:
        founded_year = int(match.group(1))

        # Try to extract original year from parentheses
        original_match = re.search(r'(\d{4})', match.group(2))
        original_year = int(original_match.group(1)) if original_match else None

        return founded_year, original_year

    # Simple year format
    try:
        return int(founded_str), None
    except:
        return None, None


def transform_sp500_data(csv_path):
    """
    Transform SP500 company entities data from CSV to structured format.

    Args:
        csv_path: Path to the CSV file

    Returns:
        DataFrame with transformed and cleaned data
    """
    print(f"\nProcessing {csv_path}...")

    # Read CSV file
    df = pd.read_csv(csv_path)

    print(f"Original data shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")

    # Clean and transform each column
    print("\nTransforming data...")

    # Basic text cleaning
    df['Symbol'] = df['Symbol'].apply(clean_text)
    df['Security'] = df['Security'].apply(clean_text)
    df['GICS Sector'] = df['GICS Sector'].apply(clean_text)
    df['GICS Sub-Industry'] = df['GICS Sub-Industry'].apply(clean_text)

    # Parse headquarters location
    print("  Parsing headquarters locations...")
    location_parsed = df['Headquarters Location'].apply(parse_location)
    df['City'] = location_parsed.apply(lambda x: x[0] if x else None)
    df['State'] = location_parsed.apply(lambda x: x[1] if x else None)
    df['Country'] = location_parsed.apply(lambda x: x[2] if x else None)

    # Parse dates
    print("  Converting dates...")
    df['Date Added'] = df['Date added'].apply(parse_date)

    # Extract year, month, quarter from Date Added
    # Since Date Added is now a date object, we need to handle it differently
    df['Year Added'] = df['Date Added'].apply(lambda x: x.year if x else None)
    df['Month Added'] = df['Date Added'].apply(lambda x: x.month if x else None)
    df['Quarter Added'] = df['Date Added'].apply(lambda x: (x.month - 1) // 3 + 1 if x else None)

    # Parse founded year
    print("  Parsing founded years...")
    founded_parsed = df['Founded'].apply(parse_founded_year)
    df['Founded Year'] = founded_parsed.apply(lambda x: x[0] if x else None)
    df['Original Founded Year'] = founded_parsed.apply(lambda x: x[1] if x else None)

    # Calculate company age (as of 2024)
    current_year = 2024
    df['Company Age'] = df.apply(
        lambda row: current_year - row['Founded Year'] if pd.notna(row['Founded Year']) else None,
        axis=1
    )

    # Convert CIK to integer (handle missing values)
    print("  Converting numeric fields...")
    df['CIK'] = pd.to_numeric(df['CIK'], errors='coerce').astype('Int64')

    # Create derived columns for analysis
    print("  Creating derived columns...")

    # Company age category
    def categorize_age(age):
        if pd.isna(age):
            return None
        elif age < 10:
            return 'Startup'
        elif age < 25:
            return 'Growth'
        elif age < 50:
            return 'Mature'
        elif age < 100:
            return 'Established'
        else:
            return 'Century Old'

    df['Age Category'] = df['Company Age'].apply(categorize_age)

    # Sector grouping for broader categories
    sector_groups = {
        'Information Technology': 'Technology',
        'Communication Services': 'Technology',
        'Financials': 'Finance',
        'Real Estate': 'Finance',
        'Health Care': 'Healthcare',
        'Consumer Discretionary': 'Consumer',
        'Consumer Staples': 'Consumer',
        'Industrials': 'Industrial',
        'Materials': 'Industrial',
        'Energy': 'Resources',
        'Utilities': 'Resources'
    }

    df['Sector Group'] = df['GICS Sector'].map(sector_groups)

    # Flag for international companies
    df['Is International'] = df['Country'].apply(lambda x: x != 'USA' if pd.notna(x) else False)

    # Create a clean ID column (row number)
    df['Company ID'] = range(1, len(df) + 1)

    # Select and reorder columns for final output
    output_columns = [
        'Company ID',
        'Symbol',
        'Security',
        'GICS Sector',
        'Sector Group',
        'GICS Sub-Industry',
        'City',
        'State',
        'Country',
        'Is International',
        'Date Added',
        'Year Added',
        'Month Added',
        'Quarter Added',
        'Founded Year',
        'Original Founded Year',
        'Company Age',
        'Age Category',
        'CIK'
    ]

    # Create final dataframe with selected columns
    df_final = df[output_columns].copy()

    # Set Symbol as index for easy lookup
    df_final.set_index('Symbol', inplace=True)

    print(f"\nTransformed data shape: {df_final.shape}")

    # Display summary statistics
    print_summary_statistics(df_final)

    return df_final


def print_summary_statistics(df):
    """Print summary statistics for the transformed data."""

    print("\nSummary Statistics:")
    print("=" * 60)

    # Basic counts
    print(f"Total companies: {len(df)}")
    print(f"Unique sectors: {df['GICS Sector'].nunique()}")
    print(f"Unique sub-industries: {df['GICS Sub-Industry'].nunique()}")
    print(f"International companies: {df['Is International'].sum()}")

    print("\nCompanies by Sector Group:")
    sector_counts = df['Sector Group'].value_counts()
    for sector, count in sector_counts.items():
        print(f"  {sector}: {count} ({count/len(df)*100:.1f}%)")

    print("\nCompanies by Age Category:")
    age_counts = df['Age Category'].value_counts()
    for category, count in age_counts.items():
        print(f"  {category}: {count} ({count/len(df)*100:.1f}%)")

    print("\nTop 5 States by Company Count:")
    state_counts = df['State'].value_counts().head(5)
    for state, count in state_counts.items():
        print(f"  {state}: {count}")

    # Age statistics
    age_stats = df['Company Age'].describe()
    print(f"\nCompany Age Statistics:")
    print(f"  Mean: {age_stats['mean']:.1f} years")
    print(f"  Median: {age_stats['50%']:.1f} years")
    print(f"  Min: {age_stats['min']:.0f} years")
    print(f"  Max: {age_stats['max']:.0f} years")

    # Missing data summary
    print("\nMissing Data Summary:")
    missing_counts = df.isnull().sum()
    missing_pct = (missing_counts / len(df)) * 100
    for col in missing_counts[missing_counts > 0].index:
        print(f"  {col}: {missing_counts[col]} ({missing_pct[col]:.1f}%)")


def save_to_parquet(df, output_path):
    """
    Save DataFrame to Parquet file (optimized for Spark).

    Args:
        df: DataFrame to save
        output_path: Path for output Parquet file
    """
    # Reset index to include Symbol as a column
    df_to_save = df.reset_index()

    # Clean column names for Spark compatibility
    df_to_save.columns = (
        df_to_save.columns
        .str.replace(' ', '_')
        .str.replace('-', '_')
        .str.lower()
    )

    # Convert date objects to date type for Parquet
    # This ensures the date is stored as date32 type in Parquet (not timestamp)
    if 'date_added' in df_to_save.columns:
        # Convert to pandas datetime first, then to date only
        df_to_save['date_added'] = pd.to_datetime(df_to_save['date_added'])
        df_to_save['date_added'] = df_to_save['date_added'].dt.date

    # Save to Parquet with Spark-compatible settings
    df_to_save.to_parquet(
        output_path,
        index=False,
        engine='pyarrow',
        compression='snappy'  # Spark default compression
    )

    print(f"\nSaved to Parquet: {output_path}")
    print(f"  Rows: {len(df_to_save)}")
    print(f"  Columns: {len(df_to_save.columns)}")


def save_to_json(df, output_path):
    """
    Save DataFrame to JSON file (alternative format).

    Args:
        df: DataFrame to save
        output_path: Path for output JSON file
    """
    # Reset index to include Symbol as a column
    df_to_save = df.reset_index()

    # Convert date/datetime columns to string for JSON serialization
    # Date Added is now a date object (not datetime64), so handle it explicitly
    if 'date_added' in df_to_save.columns:
        df_to_save['date_added'] = df_to_save['date_added'].apply(
            lambda x: x.strftime('%Y-%m-%d') if x else None
        )

    # Save to JSON with readable formatting
    df_to_save.to_json(
        output_path,
        orient='records',
        indent=2,
        date_format='iso'
    )

    print(f"\nSaved to JSON: {output_path}")
    print(f"  Rows: {len(df_to_save)}")
    print(f"  Columns: {len(df_to_save.columns)}")


def main():
    """Main function to process SP500 company entities data."""

    parser = argparse.ArgumentParser(
        description='Transform SP500 company entities data for Spark DataFrame ingestion'
    )
    parser.add_argument(
        '--input',
        type=str,
        default='sp500_company_entities.csv',
        help='Path to input CSV file (default: sp500_company_entities.csv)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Path for output file (default: auto-generated based on format)'
    )
    parser.add_argument(
        '--format',
        choices=['parquet', 'json', 'both'],
        default='parquet',
        help='Output format (default: parquet)'
    )

    args = parser.parse_args()

    # Set input path
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        return

    # Process the data
    try:
        # Transform the data
        transformed_df = transform_sp500_data(input_path)

        # Determine output paths
        if args.output:
            output_base = Path(args.output).stem
            output_dir = Path(args.output).parent
        else:
            output_base = 'sp500_company_entities'
            output_dir = Path('.')

        # Save in requested format(s)
        if args.format in ['parquet', 'both']:
            parquet_path = output_dir / f"{output_base}.parquet"
            save_to_parquet(transformed_df, parquet_path)

        if args.format in ['json', 'both']:
            json_path = output_dir / f"{output_base}.json"
            save_to_json(transformed_df, json_path)

        print("\n✓ Transformation completed successfully!")
        print("\nThe data is now ready for Spark DataFrame ingestion.")
        print("Example Spark usage:")
        print(f"  spark.read.parquet('{output_base}.parquet')")

    except Exception as e:
        print(f"\n✗ Error during transformation: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()