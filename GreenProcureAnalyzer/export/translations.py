"""Output-language translation maps.

Column headers are translated when Config.output_language == "EN".
"""
from __future__ import annotations


# Column header translations applied when Config.output_language == "EN".
COLUMN_TRANSLATIONS_EN = {
    # Source data columns
    "Text": "Product",
    "USt-%": "VAT_pct",
    "Soll Brutto": "Gross_Amount",
    "Soll Netto": "Net_Amount",
    "Betrag in Hauswährung": "Net_Amount",
    "Jahr": "Year",
    "Periode": "Period",
    "Hinweis": "Note",
    "Buchungsdatum": "Booking_Date",
    "Belegdatum": "Document_Date",
    "Postbezeichnung": "Post_Description",
    "Warentyp": "Goods_Type",
    "Menge (in Gramm)": "Quantity_g",
    "Anmerkung": "Comment",
    "Ansatzbezeichnung": "Budget_Line",
    "Hauswährung": "Currency",
    "Buchungsschlüssel": "Booking_Key",
    "Gramm Ware pro Euro": "Grams_per_Euro",
    # Pipeline columns
    "municipality": "Municipality",
    "period": "Period",
    "cpv_code": "CPV_Code",
    "cpv_label": "CPV_Label",
    "cpv_division": "CPV_Division",
    "total_value": "Total_Value",
    "line_count": "Line_Count",
    "mean_value": "Mean_Value",
    "std_value": "Std_Value",
    "cov_value": "CoV_Value",
    "value_share": "Value_Share",
    "cumulative_share": "Cumulative_Share",
    "n_periods": "N_Periods",
    "n_periods_active": "N_Periods_Active",
    "decision": "Decision",
    "confidence": "Confidence",
    "rationale": "Rationale",
    "tier": "Tier",
    "ABC_within_division": "ABC_within_Division",
    # CO2 columns (only present when enable_co2)
    "co2_factor": "CO2_Factor",
    "co2_unit": "CO2_Unit",
    "co2_source": "CO2_Source",
    "co2_estimate": "CO2_Estimate",
}


def translate_columns(df, output_language: str = "DE"):
    """Return a copy of df with translated column names if output_language
    is 'EN'. Otherwise returns df unchanged.
    """
    if output_language != "EN":
        return df
    mapping = {c: COLUMN_TRANSLATIONS_EN.get(c, c) for c in df.columns}
    return df.rename(columns=mapping)
