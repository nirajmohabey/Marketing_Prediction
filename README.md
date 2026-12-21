# Sales target prediction

The training notebook explores a monthly sales target set 10% above the previous month’s sales. The Flask form estimates units sold from the salesperson, product, month, and target.

The server expects a fitted model at `server/artifacts/Sales_model.pkl`. Train or supply that file before starting the app from the `server/` directory.

Install `server/requirements.txt` and the estimator dependencies used to train
your trusted model. From the repository root, run `python server/app.py` to
serve the form through Waitress at `http://127.0.0.1:5000`.

The prediction endpoint accepts URL-encoded forms up to 4 KiB. It checks the
two codes against the fitted dictionaries, months from 1 to 12, and finite
targets from zero to one billion units. Each process accepts up to 60 attempts
per minute and runs two predictions at a time. If using a reverse proxy, set
the same 4 KiB request limit and apply connection and rate limits there.

Run `python -m pytest -q` with pytest installed. Tests use a synthetic estimator.
