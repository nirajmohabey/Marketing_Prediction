# Sales target prediction

Estimate achieved units from product, salesperson, month and planned units. Use Python 3.12 and run these commands from the repository root.

The sales data in `Final Dataset.xlsx` is made up. It holds no real company, product or salesperson records.

```sh
python -m pip install -r server/requirements.txt pytest
python model/highway_to_hell.py
python -m pytest -q
python server/app.py
```

Open http://127.0.0.1:5000. Training creates a local `server/artifacts/Sales_model.pkl` containing the forest, feature order, both fitted class lists and the last month's sales. Retrain and restart the server when the workbook or dependencies change. Use only locally trained, trusted pickles. Legacy standalone JSON lists and unbundled estimators are incompatible. The server rejects unknown codes, months outside 1–12 and targets outside 0–1,000,000,000. The sample only covers October to December 2019.

## Evaluation

Each month after October is scored by a model trained only on earlier months. The same rows are scored by two simple rules: the planned target, and the units the same product and salesperson sold in the previous month (or the target if there is no sale). Rows with an unseen product or salesperson are counted and left out.

| Month | Rows scored | Forest MAE | Target MAE | Previous month MAE |
|---|---|---|---|---|
| November 2019 | 6,585 | 1,648 | **1,363** | 1,910 |
| December 2019 | 7,233 | 1,373 | 1,720 | **1,090** |

**The forest does not beat the simple rules.** In each month one rule is clearly better, but it is a different rule each time. Three months are too few to choose between them, so the form shows the last recorded month next to the estimate. Adding the previous month as a model input was also tested. It did not beat the best rule in December, and November has no earlier month to learn it from.

After evaluation, a separate deployment fit uses all 22,469 rows, including all 86 products and 224 salespeople. Neither the form nor validation learns new category positions. The notebook uses the same training functions.

POST /predict accepts URL-encoded forms up to 4 KiB. The process permits 60 attempts per minute and two simultaneous predictions.
