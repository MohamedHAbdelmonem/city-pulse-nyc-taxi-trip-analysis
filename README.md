# City Pulse · NYC Taxi Trip Analysis

An exploratory analysis of January 2024 NYC yellow taxi trips, with a separate HTML dashboard for browsing the results. The notebook examines trip characteristics and derives measures such as fare per mile, average speed and weekend travel.

~~~text
dashboard/index.html       Browser dashboard
notebooks/Project_DA.ipynb  Data loading, transformations and analysis
requirements.txt           Jupyter and analysis dependencies
~~~

## Open the dashboard

Open [dashboard/index.html](dashboard/index.html) in a browser. Internet access may be needed for third-party browser assets.

## Reproduce the notebook

Use PowerShell from the repository root:

~~~powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyter lab
~~~

Open [Project_DA.ipynb](notebooks/Project_DA.ipynb) and run the cells in order. The first data cell fetches the [January 2024 Parquet file](https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet). A later cell writes yellow_tripdata_2024-01.csv beside the notebook, so leave enough disk space. The dashboard is supplied as its own HTML file.
