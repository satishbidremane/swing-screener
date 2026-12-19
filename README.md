# Weekly swing screener

Scans NSE stocks every Saturday and publishes a shortlist page (`docs/index.html`) and a spreadsheet (`docs/results.csv`).

Setups in version 1 (weekly bars):

- **200 EMA reclaim:** weekly close 0 to 5% above the 200-week EMA.
- **ATH breakout:** weekly close within 3% of the all-time high, after a tight 10-week base.

Only stocks with at least 200 weekly bars, median traded value of 5 crore a day and price above 30 rupees are scanned.
All numbers are in the SETTINGS block at the top of `screener.py`.

If the scan cannot download the NSE stock list, download `EQUITY_L.csv` from nseindia.com, upload it here renamed to `tickers.csv`, and run the workflow again.

This is a screening tool, not investment advice.
