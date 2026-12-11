"""T16.1e: adapt the public Greenprocure-Austria-Dataset files for the pipeline.

The public files are not changed; this writes adapted copies.
  A: 'Soll Brutto' -> 'Rechnung Brutto' (the configured cost column); P1's own
     columns (USt-%, Soll Netto, Menge (in Gramm), Anmerkung) are dropped.
  B: the keyless rows (725 daily subtotals and the grand total) are dropped;
     'Steuerkennzeichen' is added from the original export by matching on
     Buchungsdatum, Belegdatum, Belegart, Buchungsschluessel and amount (with an
     occurrence index for repeated keys); P1's own columns are dropped.
     The gross-up (V2 x1.20, V1 x1.10) is left to the pipeline's config.

Usage: python adapt_public.py PUBLIC_DATASET_DIR OUT_DIR [ORIGINALS_DATASET_DIR]
Without ORIGINALS_DATASET_DIR (the municipality's accounting export, not public) B gets no
'Steuerkennzeichen' column and stays on the amounts as booked (net where input tax is deductible):
EUR 447,122 instead of 454,740 for 2018-2022.
Prints aggregates only.
"""
import sys
from pathlib import Path

import pandas as pd

pub, out = Path(sys.argv[1]), Path(sys.argv[2])
orig = Path(sys.argv[3]) if len(sys.argv) > 3 else None
out.mkdir(parents=True, exist_ok=True)

# --- A -----------------------------------------------------------------
a = pd.read_excel(pub / "MunicipalityA.xlsx")
keep_a = ["Buchungsdatum", "Text", "Soll Brutto", "Jahr", "Periode",
          "Ansatzbezeichnung", "Postbezeichnung", "Hinweis"]
a = a[keep_a].rename(columns={"Soll Brutto": "Rechnung Brutto"})
a.to_excel(out / "MunicipalityA.xlsx", sheet_name="Haushaltsbuchungen", index=False)
print(f"A: {len(a)} rows, EUR {a['Rechnung Brutto'].sum():,.2f}")

# --- B -----------------------------------------------------------------
b = pd.read_excel(pub / "MunicipalityB.xlsx")
n0 = len(b)
b = b[b["Buchungsschlüssel"].notna()].reset_index(drop=True)
print(f"B: {n0} rows, dropped {n0 - len(b)} keyless rows (subtotals, total) -> {len(b)}")

if orig is not None:
    o = pd.read_excel(orig / "MunicipalityB.xlsx")
    o = o[o["Buchungsschlüssel"].notna()].reset_index(drop=True)
    KEY = ["Buchungsdatum", "Belegdatum", "Belegart", "Buchungsschlüssel", "Betrag in Hauswährung"]


    def keyed(d):
        k = d[KEY].copy()
        k["Betrag in Hauswährung"] = k["Betrag in Hauswährung"].round(2)
        k = k.astype(str)
        k["occ"] = k.groupby(KEY).cumcount()
        return k


    kb, ko = keyed(b), keyed(o)
    ko["Steuerkennzeichen"] = o["Steuerkennzeichen"].values
    m = kb.merge(ko, how="left", on=KEY + ["occ"], validate="one_to_one")
    assert len(m) == len(b)
    missing = int(m["Steuerkennzeichen"].isna().sum())
    print(f"B: tax code matched for {len(b) - missing} of {len(b)} rows")
    assert missing == 0, "unmatched rows"
    # keys whose rows carry different tax codes in the originals: order decides
    amb = ko.groupby(KEY)["Steuerkennzeichen"].nunique()
    print(f"B: {int((amb > 1).sum())} keys with more than one tax code in the originals "
          f"({sorted(set(ko.set_index(KEY).loc[amb[amb > 1].index, 'Steuerkennzeichen']))})")

keep_b = ["Buchungsdatum", "Jahr", "Belegdatum", "Buchungsschlüssel", "Belegart",
          "Betrag in Hauswährung", "Hauswährung", "Text"]
b = b[keep_b].copy()
if orig is None:
    b.to_excel(out / "MunicipalityB.xlsx", sheet_name="Tabelle1", index=False)
    print(f"B: no originals given, no tax code: EUR {b['Betrag in Hauswährung'].sum():,.2f} as booked")
else:
    b["Steuerkennzeichen"] = m["Steuerkennzeichen"].values
    b.to_excel(out / "MunicipalityB.xlsx", sheet_name="Tabelle1", index=False)
    rates = {"V2": 0.2, "V1": 0.1}
    gross = b["Betrag in Hauswährung"] * (1 + b["Steuerkennzeichen"].map(rates).fillna(0))
    print(f"B: booked EUR {b['Betrag in Hauswährung'].sum():,.2f}, after gross-up EUR {gross.sum():,.2f}")
    print("B tax codes:", b["Steuerkennzeichen"].value_counts().to_dict())
