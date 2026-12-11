"""Excel exports for all analytic frames."""
from __future__ import annotations

from pathlib import Path

from ..config import Config
from ..tableConfig import TableRunConfig
from ..pipeline import frame_keys as K
from .translations import translate_columns


def export_all(rc: TableRunConfig, cfg: Config) -> None:
    out_dir = Path(rc.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = rc.municipality_label + "_"

    to_emit = [
        (K.WITH_CPV,       p + "transactions_with_cpv.xlsx"),
        (K.PROCUREMENT_ITEMS, p + "procurement_items_all.xlsx"),
        (K.CONSUMABLES,    p + "consumables.xlsx"),
        (K.CAPITAL_GOODS,  p + "capital_goods.xlsx"),
        (K.FUELS,          p + "fuels.xlsx"),
        (K.ABC,            p + "ABC_spend.xlsx"),
        (K.ABC_CO2,        p + "ABC_CO2.xlsx"),
        (K.ABC_CO2_CAPITAL, p + "ABC_CO2_capital.xlsx"),
        (K.XYZ,            p + "XYZ.xlsx"),
        (K.ABC_XYZ,        p + "ABC_XYZ.xlsx"),
        (K.METRICS,        p + "pipeline_metrics.xlsx"),
    ]
    for key, fname in to_emit:
        df = rc.frames.get(key)
        if df is None or len(df) == 0:
            continue
        df_out = df if key == K.METRICS else translate_columns(df, cfg.output_language)
        path = out_dir / fname
        df_out.to_excel(path, index=False)
        print(f"  [export] wrote {path} ({len(df_out)} rows)")
