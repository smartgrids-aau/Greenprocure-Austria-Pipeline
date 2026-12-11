"""Canonical keys used in TableRunConfig.frames.

A single source of truth so stages don't drift on naming.
"""

RAW = "raw"                      # Raw loaded transactions
TIME_FILTERED = "time_filtered"  # After year filter
NORMALIZED = "normalized"        # After text normalization + term replacement
WITH_CPV = "with_cpv"            # After CPV classification + item_type (one row per transaction)
PROCUREMENT_ITEMS = "procurement_items"  # Long-format aggregate, (period, cpv_code) keyed
CONSUMABLES = "consumables"      # procurement_items — consumables only (main analysis)
CAPITAL_GOODS = "capital_goods"  # procurement_items — capital / investment goods only
FUELS = "fuels"                  # procurement_items — fuels only (separate reporting)
ABC = "abc"                      # Spend-based ABC, one row per CPV code (consumables)
ABC_CO2 = "abc_co2"              # CO2-based ABC, one row per CPV code (consumables with estimates)
ABC_CO2_CAPITAL = "abc_co2_capital"  # CO2-based ABC, one row per CPV code (capital goods with estimates)
XYZ = "xyz"                      # XYZ table, one row per CPV code (consumables)
ABC_XYZ = "abc_xyz"              # Spend-ABC + XYZ joined, headline deliverable
METRICS = "metrics"              # Pipeline run metrics (row counts, classification breakdown)
