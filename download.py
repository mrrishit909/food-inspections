"""Step 1: City of Chicago food inspections, July 2017 to today (data.cityofchicago.org, dataset 4ijn-s7e5).

    ./venv/bin/python download.py

One row per inspection: license number, facility type, risk category, ZIP, date, inspection type, result and the
violation text. Pages of 50,000 rows into data/raw/inspections.csv (not committed).
"""
import io
import ssl
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

OUT = Path(__file__).parent / "data" / "raw" / "inspections.csv"
COLS = "inspection_id,license_,facility_type,risk,zip,inspection_date,inspection_type,results,violations"
URL = "https://data.cityofchicago.org/resource/4ijn-s7e5.csv?"

if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    ctx = ssl.create_default_context(cafile="/etc/ssl/cert.pem")
    pages, offset = [], 0
    while True:
        q = urllib.parse.urlencode({"$select": COLS, "$where": "inspection_date >= '2017-07-01'", "$order": "inspection_id",
                                    "$limit": 50000, "$offset": offset})
        page = pd.read_csv(io.BytesIO(urllib.request.urlopen(URL + q, context=ctx, timeout=300).read()), dtype=str)
        pages.append(page)
        print(offset, len(page))
        if len(page) < 50000:
            break
        offset += 50000
    d = pd.concat(pages, ignore_index=True)
    d.to_csv(OUT, index=False)
    print(OUT, len(d), "rows")
