# Sales target prediction

Estimate achieved units from product, salesperson, month and planned units. Use Python 3.12 and run these commands from the repository root.

```sh
python -m pip install -r server/requirements.txt pytest
python model/highway_to_hell.py
python -m pytest -q
python server/app.py
```

Open http://127.0.0.1:5000. Training creates a local `server/artifacts/Sales_model.pkl` containing the forest, feature order and both fitted class lists. Retrain and restart the server when the workbook or dependencies change. Use only locally trained, trusted pickles. Legacy standalone JSON lists and unbundled estimators are incompatible. The server rejects unknown codes, months outside 1–12 and targets outside 0–1,000,000,000. The sample only covers October to December 2019.

## Evaluation

The last calendar month is held out. The October–November fit uses 14,799 rows. In December 7,233 rows had known codes and 437 had an unseen product or salesperson, so the latter are reported separately and excluded from the error metrics. On known codes the forest achieved MAE 1,373.12 units and RMSE 4,788.09. Using the planned target directly gave MAE 1,720.35. These are historical estimates on this workbook.

After evaluation, a separate deployment fit uses all 22,469 rows, including all 86 products and 224 salespeople. Neither the form nor validation learns new category positions. The notebook uses the same training functions.

POST /predict accepts URL-encoded forms up to 4 KiB. The process permits 60 attempts per minute and two simultaneous predictions.
