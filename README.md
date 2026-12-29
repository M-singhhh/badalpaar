# BadalPaar (बादल पार, "across the clouds")

**Which fields should a field officer visit first, when monsoon cloud hides them from optical satellite maps?**

> Status: early prototype. Everything runs on **simulated data**. No accuracy on real fields has been measured yet.

## The problem

A Farmer Producer Organisation (FPO) officer may look after hundreds of plots and cannot walk them all in a week. Most crop health maps use optical imagery, which cloud can block for weeks during kharif.

## The idea

1. Sentinel-1 radar sees through cloud.
2. A model learns, from clear days, how the radar signal relates to NDVI (the usual optical crop health score).
3. Each field is compared with fields at the same growth stage (same sowing week).
4. Fields well behind their neighbours go on a ranked visit list, with a short note in Hindi or English.

First target: kharif soybean, one district of Madhya Pradesh, replayed on a past season.

## How it works

```mermaid
flowchart LR
  A[Field polygons + sowing dates] --> D
  B[Sentinel-1 VV, VH] --> D[Field averages per pass]
  C[Sentinel-2 NDVI on clear days] --> D
  D --> E[Random Forest: radar to NDVI]
  E --> F[Compare with same-week fields]
  F --> G[Simple flag rule]
  G --> H[Ranked list + Hindi/English note]
```

**Features:** VV and VH backscatter (dB), VH minus VV, a dual-pol radar vegetation index, and days since sowing.

**Flag rule:** `gap = median estimate of same-week fields - this field's estimate`. A field is flagged when the gap reaches the threshold (the larger of 0.08 and twice the model's average error).

**Confidence:** *high* if behind on two passes in a row, *medium* if first seen with a large gap, otherwise *low*.

## Who does what

| Part | Tool | Role | State |
|---|---|---|---|
| Data extraction | Python, Google Earth Engine | Field averages from Sentinel-1 and Sentinel-2 | Written, not yet tested |
| Baseline model | Python, scikit-learn | Linear regression, then Random Forest | Runs on simulated data |
| Deep learning | Python, PyTorch | 1D CNN over the last 4 radar passes | Written, not yet tested |
| Speed-up | C++17, pybind11 | Refined Lee speckle filter for local rasters | Planned |
| Note wording | Language model | Rephrase fixed facts in Hindi/English | Planned (templates today) |
| Front end | HTML, JavaScript | Season replay, maps, visit list | Demo built |

The AI estimates NDVI and words the note. **The decision to flag is a rule anyone can check.**

### Why start with a Random Forest, not a CNN

A forest works with few labelled rows and is quick to train. The CNN is adopted only if it clearly beats the forest on villages neither has seen. A later option is a 2D CNN on image patches, but small plots give it little spatial context to learn from.

### Where C++ fits

Earth Engine does the heavy processing at first, and averaging pixels over a field already suppresses much of the radar speckle. C++ becomes useful if we move to downloaded GeoTIFFs and want pixel-level maps: a speckle filter and per-field statistics, called from Python through pybind11. We will profile before writing it.

## Quick start

```bash
pip install numpy pandas scikit-learn
python badalpaar.py demo                 # simulated data
python badalpaar.py demo --lang hi       # Hindi notes
pip install torch && python badalpaar.py demo --cnn
```

With real data (needs a Google Earth Engine project and `pip install earthengine-api`; run `earthengine authenticate` once):

```bash
python badalpaar.py export --fields fields.geojson --start 2025-06-15 --end 2025-10-15 \
       --project YOUR_PROJECT --out data.csv
python badalpaar.py run --data data.csv --date 2025-09-04
```

Each GeoJSON field needs `field_id`, `village` and `sow_date` (YYYY-MM-DD) properties. The CSV columns are `field_id, village, sow_date, date, vv_db, vh_db, ndvi`, with `ndvi` empty on cloudy passes.

The browser demo goes in `demo/index.html`. It is separate from the Python code, uses its own simulated data and uses a fixed 0.08 starting threshold.

## How we will test it

- **Hide whole villages** during cross-validation. Random row splits put near-identical neighbouring data in both training and test sets and make scores look too good.
- **No future data.** A replayed date trains only on earlier rows. Testing on a whole unseen season comes next.
- Report MAE, RMSE and R² for linear, Random Forest and CNN side by side, split by growth stage.
- **Test the list itself:** of the top 10 fields, how many did a person on the ground agree needed a visit? This matters more than NDVI error.

## Roadmap

- [x] Front-end demo
- [x] Python pipeline on simulated data
- [ ] Collect field boundaries and sowing dates from one FPO
- [ ] Export one past kharif season and measure real error
- [ ] Add rainfall, to separate wet-soil signal from crop change
- [ ] CNN comparison
- [ ] Field check with an officer
- [ ] C++ filtering, language model notes

## What we do not claim

- Radar shows that something changed, not why. A person still has to check.
- Sentinel-1C and 1D give a nominal 6-day repeat, but [coverage over India is not increased](https://forum.step.esa.int/t/s1a-loss-of-data-incomplete-s1c-s1d-coverage/45830). Plan on about 12 days and check real passes for your district. This tracks developing problems, not sudden events.
- Radar also responds to soil moisture and surface roughness, so rain can move the estimate.
- Satellite crop monitoring already exists in India, including [Krishi-DSS](https://pib.gov.in/PressReleaseIframePage.aspx?PRID=2045987) and [FASAL and YES-TECH](https://pib.gov.in/PressReleasePage.aspx?PRID=2151356). Our focus is the officer's visit decision and how confident we are in it.

## Research

### Radar to NDVI

| Paper | What it did | What we take from it |
|---|---|---|
| Filgueiras et al. (2019), *Remote Sensing* 11(12):1441. [doi](https://doi.org/10.3390/rs11121441) | Modelled Sentinel-2 NDVI from Sentinel-1 for soybean and maize in Brazil | Closest precedent for our crop |
| Mohite et al. (2020), *ISPRS Archives* XLIII-B3:1379. [doi](https://doi.org/10.5194/isprs-archives-XLIII-B3-2020-1379-2020) | Random Forest on rice, cotton, banana and turmeric in India. RMSE 0.08 to 0.11, R² 0.69 to 0.79 | Random Forest baseline. Soybean was not tested |
| Pandit et al. (2023), *ISPRS Annals* X-1/W1:857. [doi](https://doi.org/10.5194/isprs-annals-X-1-W1-2023-857-2023) | Related VV/VH to NDVI for winter wheat in Ujjain, Madhya Pradesh | Try the VV/VH ratio; local precedent, different season |

**The main risk:** the errors reported by Mohite et al. are as large as a 0.08 gap. Comparing neighbours may cancel some shared error, but we have to show that on real soybean fields before trusting the list.

### Deep learning

| Paper | What it did | What we take from it |
|---|---|---|
| Mazza et al. (2018), *IGARSS*, 1954-1957. [doi](https://doi.org/10.1109/IGARSS.2018.8519459) | CNN estimating NDVI from Sentinel-1 and Sentinel-2 time series | Use time history, not one image |
| Scarpa et al. (2018), *Remote Sensing* 10(2):236. [doi](https://doi.org/10.3390/rs10020236) | Three-layer CNN fusing optical, radar and elevation data, Burkina Faso | A small network is a sensible start |
| Garioud et al. (2021), *Remote Sensing of Environment*. [doi](https://doi.org/10.1016/j.rse.2021.112419) | Recurrent network regressing radar time series to NDVI | Next step if time history helps |

### Radar and crops

- Veloso et al. (2017), *Remote Sensing of Environment* 199:415-426. [doi](https://doi.org/10.1016/j.rse.2017.07.015). Compared Sentinel-1 and NDVI through the season for crops including soybean; highlights the VH/VV ratio.
- Mandal et al. (2020), *Remote Sensing of Environment* 247:111954. [doi](https://doi.org/10.1016/j.rse.2020.111954). A dual-pol radar vegetation index tested on canola, soybean and wheat. A possible extra feature (it needs more than the backscatter we export now).

### Methods and data

- Breiman (2001), Random forests, *Machine Learning* 45:5-32. [doi](https://doi.org/10.1023/A:1010933404324)
- Roberts et al. (2017), Block cross-validation, *Ecography* 40:913-929. [doi](https://doi.org/10.1111/ecog.02881)
- Lee (1980), Speckle and noise filtering by local statistics, *IEEE TPAMI* 2(2):165-168. [doi](https://doi.org/10.1109/TPAMI.1980.4766994)
- Torres et al. (2012), GMES Sentinel-1 mission, *Remote Sensing of Environment* 120:9-24. [doi](https://doi.org/10.1016/j.rse.2011.05.028)
- Gorelick et al. (2017), Google Earth Engine, *Remote Sensing of Environment* 202:18-27. [doi](https://doi.org/10.1016/j.rse.2017.06.031)
