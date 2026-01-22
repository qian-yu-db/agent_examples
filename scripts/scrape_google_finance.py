"""
Script to scrape financial data from Google Finance and save to Excel files.
Uses Selenium for browser automation to handle JavaScript-rendered content.
"""

import time
import pandas as pd
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options
from openpyxl import load_workbook
import os

# Companies to scrape
COMPANIES = {
    'meta': 'META:NASDAQ',
    'tsla': 'TSLA:NASDAQ',
    'amzn': 'AMZN:NASDAQ',
    'msft': 'MSFT:NASDAQ'
}

def setup_driver():
    """Setup Chrome driver with options."""
    options = Options()
    options.add_argument('--headless')
    options.add_argument('--no-sandbox')
    options.add_argument('--disable-dev-shm-usage')
    options.add_argument('--window-size=1920,1080')
    driver = webdriver.Chrome(options=options)
    return driver

def extract_table_data(driver, wait_time=5):
    """Extract financial table data from the current page."""
    time.sleep(wait_time)  # Wait for JavaScript to render

    data = {}
    rows = driver.find_elements(By.CSS_SELECTOR, 'table tr, div[class*="row"]')

    for row in rows:
        cells = row.find_elements(By.CSS_SELECTOR, 'td, div[class*="cell"]')
        if len(cells) >= 2:
            label = cells[0].text.strip()
            values = [cell.text.strip() for cell in cells[1:]]
            if label and values:
                data[label] = values

    return data

def click_tab(driver, tab_name):
    """Click on a specific tab (Income statement, Balance sheet, Cash flow)."""
    try:
        tab = WebDriverWait(driver, 10).until(
            EC.element_to_be_clickable((By.XPATH, f"//button[contains(text(), '{tab_name}')]"))
        )
        tab.click()
        time.sleep(2)
        return True
    except:
        return False

def switch_to_annual(driver):
    """Switch from Quarterly to Annual view."""
    try:
        dropdown = WebDriverWait(driver, 10).until(
            EC.element_to_be_clickable((By.XPATH, "//button[contains(text(), 'Quarterly')]"))
        )
        dropdown.click()
        time.sleep(1)
        annual = WebDriverWait(driver, 5).until(
            EC.element_to_be_clickable((By.XPATH, "//li[contains(text(), 'Annual')]"))
        )
        annual.click()
        time.sleep(2)
        return True
    except:
        return False

def scrape_company_financials(driver, ticker):
    """Scrape all financial data for a company."""
    url = f"https://www.google.com/finance/quote/{ticker}?tab=financials"
    driver.get(url)
    time.sleep(3)

    financials = {
        'income_statement': {},
        'balance_sheet': {},
        'cash_flow': {}
    }

    # Switch to Annual view
    switch_to_annual(driver)

    # Scrape Income Statement
    if click_tab(driver, 'Income statement'):
        financials['income_statement'] = extract_table_data(driver)

    # Scrape Balance Sheet
    if click_tab(driver, 'Balance sheet'):
        financials['balance_sheet'] = extract_table_data(driver)

    # Scrape Cash Flow
    if click_tab(driver, 'Cash flow'):
        financials['cash_flow'] = extract_table_data(driver)

    return financials

def save_to_excel(data, ticker, output_dir):
    """Save financial data to Excel files."""
    # Income Statement
    if data['income_statement']:
        df = pd.DataFrame(data['income_statement'])
        income_file = os.path.join(output_dir, 'income_statements.xlsx')
        with pd.ExcelWriter(income_file, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
            df.to_excel(writer, sheet_name=ticker, index=True)

    # Balance Sheet
    if data['balance_sheet']:
        df = pd.DataFrame(data['balance_sheet'])
        balance_file = os.path.join(output_dir, 'balance_sheets.xlsx')
        with pd.ExcelWriter(balance_file, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
            df.to_excel(writer, sheet_name=ticker, index=True)

    # Cash Flow
    if data['cash_flow']:
        df = pd.DataFrame(data['cash_flow'])
        cashflow_file = os.path.join(output_dir, 'cashflow.xlsx')
        with pd.ExcelWriter(cashflow_file, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
            df.to_excel(writer, sheet_name=ticker, index=True)

def main():
    output_dir = 'data/financials'
    os.makedirs(output_dir, exist_ok=True)

    driver = setup_driver()

    try:
        for ticker_name, ticker in COMPANIES.items():
            print(f"Scraping {ticker_name}...")
            data = scrape_company_financials(driver, ticker)
            save_to_excel(data, ticker_name, output_dir)
            print(f"Completed {ticker_name}")
    finally:
        driver.quit()

    print("All done!")

if __name__ == "__main__":
    main()
