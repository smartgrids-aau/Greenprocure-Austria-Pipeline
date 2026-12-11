# GreenProcure Austria Pipeline

Estimates the CO2-equivalent emissions behind municipal procurement spending
and runs ABC and XYZ analyses on the result. ABC analysis ranks categories by
their share of spend or emissions; XYZ analysis classifies how regularly each
category is bought. Together they show which purchases carry the most
emissions and which recur often enough for a change to take effect quickly.

This is the code behind the article listed under "Citation" below. The input
data are in the separate repository
[Greenprocure-Austria-Dataset](https://github.com/smartgrids-aau/Greenprocure-Austria-Dataset)
(release v1.3).

## What the pipeline does

For each municipality, `GreenProcureAnalyzer/run.py` executes these steps in order:

1. Load the ledger and select the duration for analysis (default years 2018–2022).
2. Split lines that name several products into one row per product, each with
   a share of the line's cost and recorded mass.
3. Normalise and canonicalise product text with the replace maps.
4. Classify each product to a CPV code (Common Procurement Vocabulary, the EU
   classification for public purchases). The order is: gates, curated seed
   table, cache, lexical match, then a local language model.
5. Estimate the mass of each product: recorded mass, a curated override, a
   count times a unit mass, or spend divided by a price per kg.
6. Assign each product a durability, capital good or consumable, from a
   curated CPV-to-durability map. Fuels and services are split off by CPV
   division.
7. Map each CPV code to ecoinvent activities through its material
   composition, and estimate emissions from mass where available, otherwise
   from spend. This step needs an ecoinvent licence (see below).
8. Aggregate, run ABC and XYZ, and export tables and plots to `Output/`.

All language-model calls use `qwen3:30b-a3b-instruct-2507-q4_K_M`, run locally
through [Ollama](https://ollama.com). Every answer the paper's run received is
included in the caches under `Output/`, so a re-run on the published data needs
no language model.

## Contents

```
GreenProcureAnalyzer/   the pipeline (run.py) and the curation tools (tools/)
dataset-pipeline/      configs, curated tables and the CPV codebook (see below)
Output/                 .cpv_cache.json and .co2_bridge_cache.json, the cached model answers
code/tools/             adapt_public.py (prepares the public data), fuel estimate,
                        checks, and paper_outputs.py (all numbers of the article;
                        needs the CO2 tables, so a licensed ecoinvent export)
tests/                  unit tests
requirements.txt        dependencies; requirements-lock.txt pins the versions of the paper's run
```

| File in `dataset-pipeline/` | Content |
|---|---|
| `MunicipalityA.json`, `MunicipalityB.json` | per-municipality config: columns, gross-up, replace maps, account groups |
| `replace_map_shared.json` | canonicalisation map shared by both municipalities |
| `cpv_seed_lookup.xlsx` | curated term → CPV code |
| `cpv_durability.json`, `cpv_durability_overrides.json` | CPV code → capital good or consumable |
| `weight_estimates.json`, `weight_overrides.xlsx` | unit masses, prices per kg and reviewed mass decisions |
| `cpv_lca_overrides.xlsx` | curated CPV → material composition and ecoinvent activities, factor columns empty |
| `vrv_labels.json` | names of the VRV account groups (Austrian municipal budget plan) |
| `anonymise.json` | empty name lists; the public data are already anonymised |
| `cpv_2008_ver_2013.xlsx` | the official CPV codebook |
| `templates/` | the structure of each file, with placeholder content, for use with other data |

The curated tables and caches contain only entries whose product text occurs
in the public data set. Entries for texts that were removed or generalised
during anonymisation are left out.

## Install

Requires Python 3.10 or later.

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements-lock.txt
```

Ollama and the model are only needed for data other than the published set:

```bash
ollama pull qwen3:30b-a3b-instruct-2507-q4_K_M
```

## Run on the public data

```bash
git clone --branch v1.3 https://github.com/smartgrids-aau/Greenprocure-Austria-Dataset ../Greenprocure-Austria-Dataset
python code/tools/adapt_public.py ../Greenprocure-Austria-Dataset/Dataset dataset-pipeline
python GreenProcureAnalyzer/run.py --enable-co2
```

`adapt_public.py` writes `dataset-pipeline/MunicipalityA.xlsx` and
`dataset-pipeline/MunicipalityB.xlsx` in the column layout the pipeline expects. The
results are written to `Output/MunicipalityA_2018_2022/` and
`Output/MunicipalityB_2018_2022/`. Without the ecoinvent file the run prints
that CO2 is disabled and produces all other tables and plots. The tests run
with `python -m pytest tests code/tools`.

## Expected results

Run as above, the output matches the article's run except for these points.

- **No CO2 estimates.** The emission factors come from ecoinvent 3.8, which is
  licensed. No factor values are published, neither in the curated tables nor
  in the caches, and the CO2 columns of the output stay empty. With your own
  ecoinvent licence, put the cumulative LCIA export as
  `dataset-pipeline/ecoinvent_cumulative_lcia.xlsx`; the activity names and
  compositions in `cpv_lca_overrides.xlsx` and in the bridge cache tell you
  which activities the article used. The pipeline does not refill the factors
  from these names: a CPV code found in the cache or the curated table without
  a factor gets no estimate. Delete those entries to have the codes mapped
  anew by the language model, or rebuild the curated table with
  `GreenProcureAnalyzer/tools/co2_curator.py`. A simple lookup by activity
  name recovers about half of the article's factors, so CO2 results from a
  new run will differ from the article.
- **Municipality B in net amounts.** The article grosses up B's bookings with
  the tax code of the accounting export, which is not published. From the
  public data, B stays at the amounts as booked: EUR 447,122 instead of
  EUR 454,740 for 2018–2022 (−1.7 %). CPV codes are the same on every line.
  Where a mass is estimated as spend divided by a price per kg (115 lines),
  it is smaller by the gross-up factor (111 lines by 1/1.20, 4 by 1/1.10);
  B's total mass is 733,631 kg instead of 738,441 kg. B's ABC and XYZ tables
  shift accordingly. 37 rationale texts in B's transaction table are empty
  because they quoted texts that are not in the public data.
- **Municipality A** gives the same CPV codes, masses, durability split and
  ABC/XYZ classes as the article's run. 30 rationale texts in the
  transaction table are empty because they quoted texts that are not in the
  public data.
- **One line in B** carries an abbreviation that the article's run removed as
  a name before classification. With the empty name lists its mass estimate
  differs (by a factor of 2); with
  the licensed factors this changes one category (CPV 30197320-5) by
  0.7 kg CO2e and changes no class.

## Not included, and why

| Not included | Reason |
|---|---|
| ecoinvent cumulative LCIA export and all emission-factor values derived from it | ecoinvent licence |
| the original accounting exports, including B's tax-code column | not published by the municipalities; the public data set is the anonymised version |
| the name lists used for anonymisation | personal data |
| cache and table entries for texts not in the public data set | they would reveal texts removed during anonymisation |

The fuel estimate (`code/tools/fuel_parameters.json`) uses public prices
(EC Weekly Oil Bulletin) and public emission factors (Umweltbundesamt,
REP-0888), not ecoinvent.

## Citation

If you use this code, please cite the article (see also `CITATION.cff`):

> Sposato, R. and Elmenreich, W. *Language-Model-Assisted Estimation of the
> CO2 Footprint of Municipal Procurement: A Pipeline Applied to the Purchase
> Ledgers of Two Austrian Municipalities*. Manuscript in preparation.

## License

MIT. See [LICENSE](LICENSE).
