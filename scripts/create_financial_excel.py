"""
Create Excel files with financial data scraped from Google Finance.
Data captured from Google Finance screenshots for META, TSLA, AMZN, MSFT.
"""

import pandas as pd
from openpyxl import load_workbook
import os

# Financial data extracted from Google Finance (Annual data)

# ============== META ==============
META_INCOME_STATEMENT = {
    'Unnamed: 0': ['Revenue', 'Cost of goods sold', 'Cost of revenue',
                  'Research and development expenses', 'Total research and development expenses',
                  'Selling, general, and admin expenses', 'Operating expense', 'Total operating expenses',
                  'Operating income', 'Other non operating income', 'EBT including unusual items',
                  'EBT excluding unusual items', 'Income tax expense', 'Effective tax rate',
                  'Other operating expenses', 'Net income', 'Net profit margin', 'Earnings per share',
                  'Interest and investment income', 'Interest expense', 'Net interest expenses',
                  'Depreciation and amortization charges', 'EBITDA', 'Gain or loss from assets sale'],
    '2020': ['85.97B', '16.69B', '16.69B', '18.45B', '-', '18.16B', '36.60B', '53.29B', '32.67B', '-34.00M',
             '33.18B', '33.18B', '4.03B', '12.16%', '-', '29.15B', '33.90%', '10.09', '672.00M', '-', '672.00M', '-', '39.53B', '-'],
    '2021': ['117.93B', '22.65B', '22.65B', '24.66B', '-', '23.87B', '48.53B', '71.18B', '46.75B', '210.00M',
             '47.28B', '47.28B', '7.91B', '16.74%', '-', '39.37B', '33.38%', '13.77', '484.00M', '-23.00M', '461.00M', '-', '54.72B', '-'],
    '2022': ['116.61B', '23.75B', '23.75B', '33.62B', '-', '25.68B', '59.30B', '83.05B', '33.56B', '127.00M',
             '28.82B', '33.88B', '5.62B', '19.50%', '-', '23.20B', '19.90%', '8.59', '461.00M', '-185.00M', '276.00M', '-', '42.24B', '-'],
    '2023': ['134.90B', '26.01B', '26.01B', '36.91B', '-', '22.98B', '59.89B', '85.90B', '49.01B', '-49.00M',
             '47.43B', '49.78B', '8.33B', '17.56%', '-', '39.10B', '28.98%', '14.87', '1.64B', '-446.00M', '1.19B', '-', '60.18B', '-'],
    '2024': ['164.50B', '30.13B', '30.13B', '43.62B', '-', '22.53B', '66.15B', '96.28B', '68.22B', '213.00M',
             '70.66B', '69.54B', '8.30B', '11.75%', '-', '62.36B', '37.91%', '23.86', '2.52B', '-715.00M', '1.80B', '-', '83.72B', '-']
}

META_BALANCE_SHEET = {
    'Unnamed: 0': ['Cash and equivalents', 'Short term investments', 'Cash and short-term investments',
                  'Total receivables', 'Inventory', 'Total accounts receivable', 'Total other current assets',
                  'Total current assets', 'Net property plant and equipment', 'Goodwill', 'Total other intangibles',
                  'Long term investments', 'Current deferred tax assets', 'Deferred tax assets long term current',
                  'Deferred tax assets long term non current', 'Current income taxes payable', 'Prepaid expenses',
                  'Total accrued expenses', 'Total other long term assets', 'Total assets', 'Total accounts payable',
                  'Short term borrowings', 'Current portion long term debt', 'Total current unearned revenue',
                  'Total other current liabilities', 'Other non current liabilities', 'Long term debt',
                  'Long term leases', 'Current portion of leases', 'Unearned revenue non current',
                  'Total liabilities', 'Total common equity', 'Retained earnings', 'Comprehensive income and other',
                  'Treasury stock', 'Total equity', 'Price to book', 'Return on assets', 'Return on capital',
                  'Return on equity', 'Tangible book value', 'Book value per share', 'Shares outstanding',
                  'Deferred charges long term', 'Pension and other post retirement benefits',
                  'Additional paid in capital', 'Total minority interest'],
    '2020': ['17.58B', '44.38B', '61.95B', '11.34B', '-', '-', '-', '75.67B', '54.98B', '19.05B', '623.00M',
             '6.23B', '-', '-', '-', '2.04B', '2.14B', '2.61B', '2.76B', '159.32B', '1.33B', '-', '-', '382.00M',
             '-', '6.41B', '-', '9.63B', '1.02B', '-', '31.03B', '128.29B', '77.35B', '927.00M', '-', '128.29B',
             '13.79', '0.1395', '0.1631', '0.2542', '108.62B', '45.03', '2.85B', '-', '-', '50.02B', '-'],
    '2021': ['16.60B', '31.40B', '48.00B', '14.04B', '-', '-', '-', '66.67B', '69.96B', '19.20B', '634.00M',
             '6.78B', '-', '-', '-', '1.26B', '4.48B', '3.15B', '2.75B', '165.99B', '4.08B', '-', '-', '-',
             '-', '7.23B', '-', '12.75B', '1.13B', '-', '41.11B', '124.88B', '69.76B', '-693.00M', '-', '124.88B',
             '13.63', '0.1797', '0.2105', '0.3110', '105.05B', '45.56', '2.72B', '-', '-', '55.81B', '-'],
    '2022': ['14.68B', '26.06B', '40.74B', '13.47B', '-', '-', '-', '59.55B', '92.19B', '20.31B', '897.00M',
             '6.20B', '-', '-', '-', '2.34B', '5.05B', '4.59B', '6.58B', '185.73B', '4.99B', '-', '-', '-',
             '-', '7.76B', '-', '15.30B', '1.37B', '-', '60.01B', '125.71B', '64.80B', '-3.53B', '-', '125.71B',
             '12.91', '0.1193', '0.1441', '0.1852', '104.51B', '48.09', '2.59B', '-', '-', '64.44B', '-'],
    '2023': ['41.86B', '23.54B', '65.40B', '16.17B', '-', '-', '-', '85.37B', '109.88B', '20.65B', '788.00M',
             '6.14B', '-', '-', '-', '3.66B', '3.69B', '6.66B', '6.79B', '229.62B', '4.85B', '-', '-', '-',
             '-', '8.88B', '-', '17.23B', '1.62B', '-', '76.46B', '153.17B', '82.07B', '-2.16B', '-', '153.17B',
             '10.38', '0.1475', '0.1787', '0.2804', '131.73B', '59.81', '2.55B', '-', '-', '73.25B', '-'],
    '2024': ['43.89B', '33.93B', '77.82B', '16.99B', '-', '-', '-', '100.05B', '136.27B', '20.65B', '915.00M',
             '6.07B', '-', '-', '-', '3.44B', '4.88B', '6.35B', '12.10B', '276.05B', '7.69B', '-', '-', '-',
             '-', '12.07B', '28.83B', '18.93B', '2.02B', '-', '93.42B', '182.64B', '102.51B', '-3.10B', '-', '182.64B',
             '8.61', '0.1686', '0.2017', '0.3714', '161.07B', '72.07', '2.53B', '-', '-', '83.23B', '-']
}

META_CASHFLOW = {
    'Unnamed: 0': ['Net income', 'Cash from operations', 'Change in inventories', 'Gain/Loss on sale of assets',
                  'Gain/Loss on sale of investments', 'Sale/Purchase of intangible assets', 'Cash from investing',
                  'Net increase/decrease in loans originated', 'Total short term debt issued', 'Total short term debt repaid',
                  'Issuance of common stock', 'Repurchase of common stock', 'Common dividends paid',
                  'Common and preferred stock dividends paid', 'Special dividend paid', 'Foreign exchange rate adjustments',
                  'Cash from financing', 'Net change in cash', 'Cash acquisitions', 'Free cash flow', 'Unlevered free cash flow'],
    '2020': ['29.15B', '38.75B', '-', '-', '-', '-', '-30.06B', '-', '-', '-', '-', '-9.84B', '-', '-', '-', '279.00M',
             '-10.29B', '-1.33B', '-388.00M', '16.01B', '16.01B'],
    '2021': ['39.37B', '57.68B', '-', '-', '-447.00M', '-', '-7.57B', '-', '-', '-', '-', '-50.05B', '-', '-', '-', '-474.00M',
             '-50.73B', '-1.09B', '-851.00M', '28.75B', '28.76B'],
    '2022': ['23.20B', '50.48B', '-', '-', '-101.00M', '-', '-28.97B', '-', '-', '-', '-', '-31.55B', '-', '-', '-', '-638.00M',
             '-22.14B', '-1.27B', '-1.31B', '15.86B', '15.97B'],
    '2023': ['39.10B', '71.11B', '-', '-', '-42.00M', '-', '-24.50B', '-', '-', '-', '-', '-26.79B', '-', '-', '-', '113.00M',
             '-19.50B', '27.23B', '-629.00M', '32.04B', '32.32B'],
    '2024': ['62.36B', '91.33B', '-', '-', '-', '-', '-47.15B', '-', '-', '-', '-', '-43.90B', '-5.07B', '-5.07B', '-', '-786.00M',
             '-40.78B', '2.61B', '-270.00M', '36.10B', '36.54B']
}

# ============== TSLA ==============
TSLA_INCOME_STATEMENT = {
    'Unnamed: 0': ['Revenue', 'Cost of goods sold', 'Cost of revenue',
                  'Research and development expenses', 'Total research and development expenses',
                  'Selling, general, and admin expenses', 'Operating expense', 'Total operating expenses',
                  'Operating income', 'Other non operating income', 'EBT including unusual items',
                  'EBT excluding unusual items', 'Income tax expense', 'Effective tax rate',
                  'Other operating expenses', 'Net income', 'Net profit margin', 'Earnings per share',
                  'Interest and investment income', 'Interest expense', 'Net interest expenses',
                  'Depreciation and amortization charges', 'EBITDA', 'Gain or loss from assets sale'],
    '2020': ['31.54B', '24.91B', '24.91B', '1.49B', '-', '3.19B', '4.68B', '29.59B', '1.95B', '-8.00M',
             '1.15B', '1.11B', '292.00M', '25.30%', '-', '721.00M', '2.29%', '0.75', '30.00M', '-748.00M', '-718.00M', '-', '4.27B', '-'],
    '2021': ['53.82B', '40.22B', '40.22B', '2.59B', '-', '4.52B', '7.08B', '47.30B', '6.52B', '38.00M',
             '6.34B', '6.34B', '699.00M', '11.02%', '-27.00M', '5.52B', '10.25%', '2.26', '56.00M', '-371.00M', '-315.00M', '-', '9.43B', '-'],
    '2022': ['81.46B', '60.61B', '60.61B', '3.08B', '-', '3.95B', '7.16B', '67.77B', '13.69B', '46.00M',
             '13.72B', '13.76B', '1.13B', '8.25%', '140.00M', '12.56B', '15.41%', '4.07', '297.00M', '-191.00M', '106.00M', '-', '17.24B', '-'],
    '2023': ['96.77B', '79.11B', '79.11B', '3.97B', '-', '4.80B', '8.77B', '87.88B', '8.89B', '50.00M',
             '9.97B', '9.97B', '-5.00B', '-50.15%', '-', '15.00B', '15.50%', '3.12', '1.07B', '-156.00M', '910.00M', '-', '13.56B', '-'],
    '2024': ['97.69B', '80.24B', '80.24B', '4.54B', '-', '5.15B', '9.79B', '90.03B', '7.66B', '638.00M',
             '8.99B', '9.57B', '1.84B', '20.43%', '101.00M', '7.09B', '7.26%', '2.42', '1.57B', '-350.00M', '1.22B', '-', '13.03B', '-']
}

TSLA_BALANCE_SHEET = {
    'Unnamed: 0': ['Cash and equivalents', 'Short term investments', 'Cash and short-term investments',
                  'Total receivables', 'Inventory', 'Total accounts receivable', 'Total other current assets',
                  'Total current assets', 'Net property plant and equipment', 'Goodwill', 'Total other intangibles',
                  'Long term investments', 'Current deferred tax assets', 'Deferred tax assets long term current',
                  'Deferred tax assets long term non current', 'Current income taxes payable', 'Prepaid expenses',
                  'Total accrued expenses', 'Total other long term assets', 'Total assets', 'Total accounts payable',
                  'Short term borrowings', 'Current portion long term debt', 'Total current unearned revenue',
                  'Total other current liabilities', 'Other non current liabilities', 'Long term debt',
                  'Long term leases', 'Current portion of leases', 'Unearned revenue non current',
                  'Total liabilities', 'Total common equity', 'Retained earnings', 'Comprehensive income and other',
                  'Treasury stock', 'Total equity', 'Price to book', 'Return on assets', 'Return on capital',
                  'Return on equity', 'Tangible book value', 'Book value per share', 'Shares outstanding',
                  'Deferred charges long term', 'Pension and other post retirement benefits',
                  'Additional paid in capital', 'Total minority interest'],
    '2020': ['19.38B', '-', '19.38B', '1.90B', '4.10B', '-', '-', '26.72B', '23.38B', '207.00M', '-',
             '-', '-', '-', '-', '-', '1.35B', '5.97B', '1.46B', '52.15B', '6.05B', '2.13B', '1.76B', '1.46B',
             '-', '3.33B', '9.56B', '-', '-', '1.28B', '28.42B', '22.23B', '-5.40B', '363.00M', '-', '22.23B',
             '53.74', '0.0199', '0.0260', '0.0469', '22.02B', '6.62', '3.18B', '-', '-', '27.26B', '1.50B'],
    '2021': ['17.58B', '131.00M', '17.71B', '1.91B', '5.76B', '-', '-', '27.10B', '31.18B', '200.00M', '-',
             '-', '-', '-', '-', '-', '1.38B', '5.72B', '1.80B', '62.13B', '10.03B', '1.59B', '1.22B', '2.37B',
             '-', '3.55B', '5.25B', '-', '-', '1.64B', '30.55B', '30.19B', '331.00M', '-130.00M', '-', '30.19B',
             '43.68', '0.1045', '0.1321', '0.2146', '29.99B', '9.41', '3.19B', '-', '-', '29.98B', '1.39B'],
    '2022': ['16.25B', '5.93B', '22.19B', '2.95B', '12.84B', '-', '-', '40.92B', '36.64B', '194.00M', '-',
             '-', '-', '-', '-', '-', '2.94B', '6.47B', '2.03B', '82.34B', '15.25B', '1.50B', '1.50B', '2.80B',
             '-', '4.96B', '1.60B', '-', '-', '2.80B', '36.44B', '44.70B', '12.88B', '-361.00M', '-', '44.70B',
             '14.45', '0.1692', '0.2040', '0.3161', '44.51B', '13.70', '3.16B', '-', '-', '32.18B', '1.19B'],
    '2023': ['16.40B', '12.70B', '29.09B', '3.07B', '13.63B', '-', '-', '49.62B', '45.91B', '253.00M', '-',
             '-', '-', '-', '-', '-', '3.39B', '8.17B', '4.53B', '106.62B', '14.43B', '2.37B', '2.37B', '3.38B',
             '-', '6.69B', '2.86B', '-', '-', '3.03B', '43.01B', '62.63B', '27.88B', '-364.00M', '-', '62.63B',
             '20.24', '0.1538', '0.1811', '0.2755', '62.38B', '17.01', '3.18B', '-', '-', '35.09B', '998.00M'],
    '2024': ['16.14B', '20.42B', '36.56B', '3.52B', '13.18B', '-', '-', '57.95B', '51.93B', '254.00M', '-',
             '-', '-', '-', '-', '-', '3.67B', '10.32B', '5.39B', '122.07B', '15.11B', '2.99B', '2.02B', '3.90B',
             '-', '8.58B', '4.15B', '-', '-', '3.25B', '48.30B', '72.67B', '34.97B', '-368.00M', '-', '72.67B',
             '28.87', '0.0676', '0.0799', '0.1147', '72.42B', '22.00', '3.21B', '-', '-', '38.07B', '1.10B']
}

TSLA_CASHFLOW = {
    'Unnamed: 0': ['Net income', 'Cash from operations', 'Change in inventories', 'Gain/Loss on sale of assets',
                  'Gain/Loss on sale of investments', 'Sale/Purchase of intangible assets', 'Cash from investing',
                  'Net increase/decrease in loans originated', 'Total short term debt issued', 'Total short term debt repaid',
                  'Issuance of common stock', 'Repurchase of common stock', 'Common dividends paid',
                  'Common and preferred stock dividends paid', 'Special dividend paid', 'Foreign exchange rate adjustments',
                  'Cash from financing', 'Net change in cash', 'Cash acquisitions', 'Free cash flow', 'Unlevered free cash flow'],
    '2020': ['721.00M', '5.94B', '-422.00M', '-', '-', '-', '-3.13B', '-', '-', '-', '12.27B', '-', '-', '-', '-', '-171.00M',
             '9.97B', '12.64B', '-13.00M', '2.79B', '3.36B'],
    '2021': ['5.52B', '11.50B', '-1.71B', '-', '-', '-', '-8.03B', '-', '-', '-', '0', '-', '-', '-', '-', '-135.00M',
             '-5.20B', '-1.80B', '-2.01B', '3.48B', '3.74B'],
    '2022': ['12.56B', '14.72B', '-6.45B', '-', '-', '-', '-11.97B', '-', '-', '-', '0', '-', '-', '-', '-', '-201.00M',
             '-3.52B', '-955.00M', '-1.10B', '7.57B', '7.72B'],
    '2023': ['15.00B', '13.26B', '-519.00M', '-', '-', '-', '-15.58B', '-', '-', '-', '0', '-', '-', '-', '-', '10.00M',
             '2.16B', '-152.00M', '-18.00M', '4.36B', '4.46B'],
    '2024': ['7.09B', '14.92B', '441.00M', '-', '-', '-', '-15.62B', '-', '-', '-', '0', '-', '-', '-', '-', '-56.00M',
             '656.00M', '-139.00M', '-77.00M', '3.60B', '3.79B']
}

# ============== AMZN ==============
AMZN_INCOME_STATEMENT = {
    'Unnamed: 0': ['Revenue', 'Cost of goods sold', 'Cost of revenue',
                  'Research and development expenses', 'Total research and development expenses',
                  'Selling, general, and admin expenses', 'Operating expense', 'Total operating expenses',
                  'Operating income', 'Other non operating income', 'EBT including unusual items',
                  'EBT excluding unusual items', 'Income tax expense', 'Effective tax rate',
                  'Other operating expenses', 'Net income', 'Net profit margin', 'Earnings per share',
                  'Interest and investment income', 'Interest expense', 'Net interest expenses',
                  'Depreciation and amortization charges', 'EBITDA', 'Gain or loss from assets sale'],
    '2020': ['386.06B', '233.31B', '233.31B', '42.74B', '-', '28.68B', '71.42B', '363.17B', '22.90B', '-2.58B',
             '24.18B', '24.18B', '2.86B', '11.83%', '-', '21.33B', '5.53%', '2.09', '555.00M', '-1.65B', '-1.09B', '-', '48.15B', '-'],
    '2021': ['469.82B', '272.34B', '272.34B', '56.05B', '-', '41.37B', '97.43B', '444.94B', '24.88B', '-14.31B',
             '38.15B', '38.15B', '4.79B', '12.56%', '-', '33.36B', '7.10%', '3.24', '448.00M', '-1.81B', '-1.36B', '-', '59.25B', '-'],
    '2022': ['513.98B', '288.83B', '288.83B', '73.21B', '-', '43.66B', '116.87B', '501.74B', '12.25B', '-16.81B',
             '-5.94B', '-5.94B', '-3.22B', '54.21%', '-', '-2.72B', '-0.53%', '-0.27', '989.00M', '-2.37B', '-1.38B', '-', '55.27B', '-'],
    '2023': ['574.79B', '304.74B', '304.74B', '85.62B', '-', '44.37B', '130.00B', '538.52B', '36.85B', '-767.00M',
             '37.68B', '37.68B', '7.12B', '18.90%', '-', '30.43B', '5.29%', '2.90', '1.21B', '-3.18B', '-1.97B', '-', '85.52B', '-'],
    '2024': ['637.96B', '329.64B', '329.64B', '99.71B', '-', '49.41B', '149.12B', '586.95B', '68.59B', '-1.29B',
             '69.15B', '69.15B', '10.22B', '14.78%', '-', '59.25B', '9.29%', '5.53', '1.85B', '-3.29B', '-1.44B', '-', '131.52B', '-']
}

AMZN_BALANCE_SHEET = {
    'Unnamed: 0': ['Cash and equivalents', 'Short term investments', 'Cash and short-term investments',
                  'Total receivables', 'Inventory', 'Total accounts receivable', 'Total other current assets',
                  'Total current assets', 'Net property plant and equipment', 'Goodwill', 'Total other intangibles',
                  'Long term investments', 'Current deferred tax assets', 'Deferred tax assets long term current',
                  'Deferred tax assets long term non current', 'Current income taxes payable', 'Prepaid expenses',
                  'Total accrued expenses', 'Total other long term assets', 'Total assets', 'Total accounts payable',
                  'Short term borrowings', 'Current portion long term debt', 'Total current unearned revenue',
                  'Total other current liabilities', 'Other non current liabilities', 'Long term debt',
                  'Long term leases', 'Current portion of leases', 'Unearned revenue non current',
                  'Total liabilities', 'Total common equity', 'Retained earnings', 'Comprehensive income and other',
                  'Treasury stock', 'Total equity', 'Price to book', 'Return on assets', 'Return on capital',
                  'Return on equity', 'Tangible book value', 'Book value per share', 'Shares outstanding',
                  'Deferred charges long term', 'Pension and other post retirement benefits',
                  'Additional paid in capital', 'Total minority interest'],
    '2020': ['42.12B', '42.27B', '84.40B', '24.54B', '23.80B', '-', '-', '132.73B', '113.11B', '15.02B', '869.00M',
             '-', '-', '-', '-', '-', '-', '44.14B', '14.30B', '321.20B', '72.54B', '-', '1.16B', '9.71B',
             '-', '17.02B', '31.82B', '52.57B', '10.37B', '-', '227.79B', '93.40B', '52.55B', '-180.00M', '-', '93.40B',
             '21.90', '0.0682', '0.0869', '0.2716', '77.51B', '9.13', '10.17B', '-', '-', '42.87B', '-'],
    '2021': ['36.22B', '59.83B', '96.05B', '32.89B', '32.64B', '-', '-', '161.58B', '160.28B', '15.37B', '4.00B',
             '-', '-', '-', '-', '-', '-', '51.78B', '17.64B', '420.55B', '78.66B', '-', '1.49B', '11.83B',
             '-', '21.99B', '48.74B', '67.60B', '11.52B', '-', '282.30B', '138.25B', '85.92B', '1.38B', '-', '138.25B',
             '14.90', '0.0879', '0.1104', '0.2759', '118.87B', '13.35', '10.17B', '-', '-', '55.54B', '-'],
    '2022': ['53.89B', '16.14B', '70.03B', '42.36B', '34.41B', '-', '-', '146.79B', '186.72B', '20.29B', '3.72B',
             '-', '-', '-', '-', '-', '-', '64.81B', '22.07B', '462.68B', '79.60B', '-', '2.20B', '13.23B',
             '-', '23.76B', '67.15B', '72.97B', '11.39B', '-', '316.63B', '146.04B', '83.52B', '-4.49B', '-', '146.04B',
             '11.77', '-0.0043', '-0.0056', '-0.0149', '122.04B', '14.05', '10.24B', '-', '-', '75.07B', '-'],
    '2023': ['73.39B', '13.39B', '86.78B', '52.25B', '33.32B', '-', '-', '172.35B', '204.18B', '22.79B', '3.78B',
             '-', '-', '-', '-', '-', '-', '78.06B', '28.59B', '527.85B', '84.98B', '-', '8.49B', '15.23B',
             '-', '26.01B', '58.31B', '77.30B', '11.48B', '-', '325.98B', '201.88B', '113.95B', '-3.04B', '-', '201.88B',
             '12.35', '0.0667', '0.0838', '0.1806', '175.31B', '19.24', '10.38B', '-', '-', '99.03B', '-'],
    '2024': ['78.68B', '12.31B', '91.00B', '61.47B', '40.12B', '-', '-', '192.58B', '235.89B', '23.04B', '3.84B',
             '-', '-', '-', '-', '-', '-', '87.23B', '36.60B', '624.89B', '88.16B', '-', '8.02B', '17.18B',
             '-', '30.29B', '52.24B', '85.17B', '12.00B', '-', '355.94B', '268.95B', '173.20B', '-7.36B', '-', '268.95B',
             '9.52', '0.1065', '0.1299', '0.2621', '242.07B', '25.14', '10.53B', '-', '-', '111.17B', '-']
}

AMZN_CASHFLOW = {
    'Unnamed: 0': ['Net income', 'Cash from operations', 'Change in inventories', 'Gain/Loss on sale of assets',
                  'Gain/Loss on sale of investments', 'Sale/Purchase of intangible assets', 'Cash from investing',
                  'Net increase/decrease in loans originated', 'Total short term debt issued', 'Total short term debt repaid',
                  'Issuance of common stock', 'Repurchase of common stock', 'Common dividends paid',
                  'Common and preferred stock dividends paid', 'Special dividend paid', 'Foreign exchange rate adjustments',
                  'Cash from financing', 'Net change in cash', 'Cash acquisitions', 'Free cash flow', 'Unlevered free cash flow'],
    '2020': ['21.33B', '66.06B', '-2.85B', '-', '3.91B', '-', '-59.61B', '-', '-', '-', '-', '-', '-', '-', '-', '618.00M',
             '-1.10B', '5.90B', '-2.33B', '26.02B', '27.35B'],
    '2021': ['33.36B', '46.33B', '-9.49B', '-', '14.31B', '-', '-58.15B', '-', '-', '-', '-', '-', '-', '-', '-', '-254.00M',
             '6.29B', '-5.91B', '-1.98B', '-9.07B', '-7.95B'],
    '2022': ['-2.72B', '46.75B', '-2.59B', '-', '13.87B', '-', '-37.60B', '-', '-', '-', '-', '-6.00B', '-', '-', '-', '-1.49B',
             '9.72B', '17.67B', '-8.32B', '-12.79B', '-11.62B'],
    '2023': ['30.43B', '84.95B', '1.45B', '-', '-118.00M', '-', '-52.96B', '-', '-', '-', '-', '-', '-', '-', '-', '390.00M',
             '-12.94B', '19.50B', '-5.84B', '32.25B', '34.02B'],
    '2024': ['59.25B', '115.88B', '-6.77B', '-', '1.29B', '-', '-87.10B', '-', '-', '-', '-', '-', '-', '-', '-', '-263.00M',
             '-23.00B', '5.29B', '-2.20B', '38.51B', '40.99B']
}

# ============== MSFT ==============
MSFT_INCOME_STATEMENT = {
    'Unnamed: 0': ['Revenue', 'Cost of goods sold', 'Cost of revenue',
                  'Research and development expenses', 'Total research and development expenses',
                  'Selling, general, and admin expenses', 'Operating expense', 'Total operating expenses',
                  'Operating income', 'Other non operating income', 'EBT including unusual items',
                  'EBT excluding unusual items', 'Income tax expense', 'Effective tax rate',
                  'Other operating expenses', 'Net income', 'Net profit margin', 'Earnings per share',
                  'Interest and investment income', 'Interest expense', 'Net interest expenses',
                  'Depreciation and amortization charges', 'EBITDA', 'Gain or loss from assets sale'],
    '2021': ['168.09B', '52.23B', '52.23B', '20.72B', '-', '25.22B', '45.94B', '98.18B', '69.92B', '-40.00M',
             '71.10B', '71.10B', '9.83B', '13.83%', '-', '61.27B', '36.45%', '8.05', '2.13B', '-2.35B', '-225.00M', '-', '83.62B', '-'],
    '2022': ['198.27B', '62.65B', '62.65B', '24.51B', '-', '27.73B', '52.24B', '114.89B', '83.38B', '333.00M',
             '83.72B', '83.72B', '10.98B', '13.11%', '-', '72.74B', '36.69%', '9.65', '2.09B', '-2.06B', '25.00M', '-', '97.98B', '-'],
    '2023': ['211.92B', '65.86B', '65.86B', '27.20B', '-', '25.05B', '52.24B', '118.11B', '88.52B', '788.00M',
             '89.69B', '89.69B', '16.95B', '18.90%', '-', '72.36B', '34.15%', '9.68', '2.99B', '-1.97B', '1.02B', '-', '104.71B', '-'],
    '2024': ['245.12B', '74.11B', '74.11B', '29.51B', '-', '28.05B', '57.56B', '131.67B', '109.43B', '-620.00M',
             '112.07B', '112.07B', '19.65B', '17.53%', '-', '88.14B', '35.96%', '11.80', '3.83B', '-2.93B', '900.00M', '-', '128.28B', '-'],
    '2025': ['278.42B', '83.17B', '83.17B', '32.84B', '-', '32.17B', '65.01B', '148.18B', '125.87B', '257.00M',
             '127.15B', '127.15B', '22.87B', '17.99%', '-', '102.87B', '36.95%', '13.79', '4.36B', '-3.05B', '1.31B', '-', '149.71B', '-']
}

MSFT_BALANCE_SHEET = {
    'Unnamed: 0': ['Cash and equivalents', 'Short term investments', 'Cash and short-term investments',
                  'Total receivables', 'Inventory', 'Total accounts receivable', 'Total other current assets',
                  'Total current assets', 'Net property plant and equipment', 'Goodwill', 'Total other intangibles',
                  'Long term investments', 'Current deferred tax assets', 'Deferred tax assets long term current',
                  'Deferred tax assets long term non current', 'Current income taxes payable', 'Prepaid expenses',
                  'Total accrued expenses', 'Total other long term assets', 'Total assets', 'Total accounts payable',
                  'Short term borrowings', 'Current portion long term debt', 'Total current unearned revenue',
                  'Total other current liabilities', 'Other non current liabilities', 'Long term debt',
                  'Long term leases', 'Current portion of leases', 'Unearned revenue non current',
                  'Total liabilities', 'Total common equity', 'Retained earnings', 'Comprehensive income and other',
                  'Treasury stock', 'Total equity', 'Price to book', 'Return on assets', 'Return on capital',
                  'Return on equity', 'Tangible book value', 'Book value per share', 'Shares outstanding',
                  'Deferred charges long term', 'Pension and other post retirement benefits',
                  'Additional paid in capital', 'Total minority interest'],
    '2021': ['14.22B', '116.11B', '130.33B', '38.04B', '2.64B', '-', '-', '184.41B', '59.72B', '49.71B', '7.80B',
             '5.98B', '-', '-', '-', '-', '-', '-', '15.08B', '333.78B', '15.16B', '8.07B', '8.07B', '41.53B',
             '-', '15.53B', '50.07B', '9.63B', '1.24B', '2.62B', '191.79B', '141.99B', '57.06B', '1.82B', '-', '141.99B',
             '14.28', '0.1979', '0.2648', '0.4709', '84.48B', '18.79', '7.55B', '-', '-', '83.11B', '-'],
    '2022': ['13.93B', '90.83B', '104.76B', '44.26B', '3.74B', '-', '-', '169.68B', '74.40B', '67.52B', '11.30B',
             '6.89B', '-', '-', '-', '-', '-', '-', '21.90B', '364.84B', '19.00B', '2.75B', '2.75B', '45.54B',
             '-', '15.53B', '47.03B', '11.49B', '1.31B', '2.87B', '198.30B', '166.54B', '84.28B', '-4.71B', '-', '166.54B',
             '10.92', '0.2114', '0.2754', '0.4759', '87.72B', '22.31', '7.46B', '-', '-', '86.94B', '-'],
    '2023': ['34.70B', '76.56B', '111.26B', '48.69B', '2.50B', '-', '-', '184.26B', '95.64B', '67.89B', '9.37B',
             '9.88B', '-', '-', '-', '-', '-', '-', '30.60B', '411.98B', '18.10B', '-', '5.25B', '50.90B',
             '-', '17.98B', '41.99B', '14.57B', '1.87B', '2.91B', '205.75B', '206.22B', '118.85B', '-6.60B', '-', '206.22B',
             '12.07', '0.1862', '0.2374', '0.3835', '129.00B', '27.70', '7.43B', '-', '-', '93.72B', '-'],
    '2024': ['18.32B', '57.23B', '75.54B', '56.92B', '1.25B', '-', '-', '159.73B', '135.59B', '119.22B', '27.60B',
             '14.60B', '-', '-', '-', '-', '-', '-', '52.13B', '512.16B', '21.99B', '-', '2.25B', '57.58B',
             '-', '25.55B', '42.69B', '19.57B', '2.44B', '3.05B', '243.69B', '268.48B', '173.14B', '-12.02B', '-', '268.48B',
             '11.51', '0.1849', '0.2354', '0.3642', '121.65B', '36.08', '7.43B', '-', '-', '107.16B', '-'],
    '2025': ['19.92B', '47.38B', '67.30B', '64.56B', '1.31B', '-', '-', '160.25B', '175.45B', '120.44B', '25.54B',
             '16.03B', '-', '-', '-', '-', '-', '-', '70.99B', '576.26B', '24.68B', '3.00B', '3.00B', '63.31B',
             '-', '31.38B', '39.93B', '25.35B', '2.92B', '3.08B', '272.67B', '303.60B', '213.51B', '-15.88B', '-', '303.60B',
             '11.73', '0.1908', '0.2426', '0.3773', '157.61B', '40.86', '7.42B', '-', '-', '105.84B', '-']
}

MSFT_CASHFLOW = {
    'Unnamed: 0': ['Net income', 'Cash from operations', 'Change in inventories', 'Gain/Loss on sale of assets',
                  'Gain/Loss on sale of investments', 'Sale/Purchase of intangible assets', 'Cash from investing',
                  'Net increase/decrease in loans originated', 'Total short term debt issued', 'Total short term debt repaid',
                  'Issuance of common stock', 'Repurchase of common stock', 'Common dividends paid',
                  'Common and preferred stock dividends paid', 'Special dividend paid', 'Foreign exchange rate adjustments',
                  'Cash from financing', 'Net change in cash', 'Cash acquisitions', 'Free cash flow', 'Unlevered free cash flow'],
    '2021': ['61.27B', '76.74B', '-737.00M', '-', '-', '-', '-27.58B', '-', '-', '-', '1.69B', '-27.39B', '-16.52B',
             '-16.52B', '-', '-113.00M', '-48.49B', '553.00M', '-8.91B', '56.12B', '57.89B'],
    '2022': ['72.74B', '89.03B', '-1.12B', '-', '-', '-', '-30.31B', '-', '-', '-', '1.84B', '-32.70B', '-18.14B',
             '-18.14B', '-', '-141.00M', '-58.88B', '-291.00M', '-22.03B', '65.15B', '66.88B'],
    '2023': ['72.36B', '87.58B', '1.24B', '-', '-', '-', '-22.68B', '-', '-', '-', '1.87B', '-22.25B', '-19.80B',
             '-19.80B', '-', '-256.00M', '-43.94B', '20.77B', '-1.50B', '59.48B', '60.99B'],
    '2024': ['88.14B', '118.55B', '1.23B', '-', '-', '-', '-56.27B', '-', '-', '-', '1.03B', '-17.25B', '-22.29B',
             '-22.29B', '-', '-446.00M', '-46.03B', '16.38B', '-69.13B', '74.07B', '76.36B'],
    '2025': ['102.87B', '134.61B', '-26.00M', '-', '-', '-', '-71.06B', '-', '-', '-', '1.18B', '-17.88B', '-24.81B',
             '-24.81B', '-', '-98.00M', '-61.36B', '1.60B', '-2.18B', '70.49B', '72.99B']
}


def add_sheet_to_excel(file_path, sheet_name, data_dict):
    """Add a new sheet to an existing Excel file."""
    df = pd.DataFrame(data_dict)

    try:
        with pd.ExcelWriter(file_path, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
            df.to_excel(writer, sheet_name=sheet_name, index=False)
        print(f"Added sheet '{sheet_name}' to {file_path}")
    except Exception as e:
        print(f"Error adding sheet: {e}")


def main():
    base_dir = '/Users/q.yu/workspace/developments/agent_examples/data/financials'

    # File paths
    balance_sheets_file = os.path.join(base_dir, 'balance_sheets.xlsx')
    income_statements_file = os.path.join(base_dir, 'income_statements.xlsx')
    cashflow_file = os.path.join(base_dir, 'cashflow.xlsx')

    # Add META data
    print("Adding META data...")
    add_sheet_to_excel(income_statements_file, 'meta', META_INCOME_STATEMENT)
    add_sheet_to_excel(balance_sheets_file, 'meta', META_BALANCE_SHEET)
    add_sheet_to_excel(cashflow_file, 'meta', META_CASHFLOW)

    # Add TSLA data
    print("Adding TSLA data...")
    add_sheet_to_excel(income_statements_file, 'tsla', TSLA_INCOME_STATEMENT)
    add_sheet_to_excel(balance_sheets_file, 'tsla', TSLA_BALANCE_SHEET)
    add_sheet_to_excel(cashflow_file, 'tsla', TSLA_CASHFLOW)

    # Add AMZN data
    print("Adding AMZN data...")
    add_sheet_to_excel(income_statements_file, 'amzn', AMZN_INCOME_STATEMENT)
    add_sheet_to_excel(balance_sheets_file, 'amzn', AMZN_BALANCE_SHEET)
    add_sheet_to_excel(cashflow_file, 'amzn', AMZN_CASHFLOW)

    # Add MSFT data
    print("Adding MSFT data...")
    add_sheet_to_excel(income_statements_file, 'msft', MSFT_INCOME_STATEMENT)
    add_sheet_to_excel(balance_sheets_file, 'msft', MSFT_BALANCE_SHEET)
    add_sheet_to_excel(cashflow_file, 'msft', MSFT_CASHFLOW)

    print("\nAll financial data has been added to the Excel files!")


if __name__ == "__main__":
    main()
