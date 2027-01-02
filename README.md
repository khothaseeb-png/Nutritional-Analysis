# 🥗 NutriScope — Nutrition Intake & Food Composition Analysis

A Streamlit dashboard that turns a raw food-composition table into a decision tool:
search 8,000+ foods, build a plate, weigh it against daily reference intakes, and watch
a regression model rediscover the Atwater energy factors from the data itself.

## What it does

| Tab | What you get |
|---|---|
| 📊 **Overview** | Live table metrics, energy distribution, macronutrient energy split, nutrient correlation heatmap, data-quality ledger |
| 🔍 **Food Explorer** | Search / filter / sort the full table, open a detail panel, see % Daily Value per portion, add foods to your plate |
| 🍽️ **My Plate** | Build an intake record — edit grams, drag to reorder, undo, save views — and compare totals against FDA Daily Values |
| 📈 **Compare & Rank** | Food-group averages, box-plot distributions, top/bottom rankings, bivariate scatter, protein-density frontier |
| 🤖 **Model Lab** | Linear Regression predicting calories from nutrients, feature-set ablation, coefficient recovery vs the Atwater factors |
| 🧬 **Data & Schema** | Column mapping with confidence levels, plus two physical self-checks: Atwater energy balance and mass balance |

---

## 🚀 Quick start

### Windows — the easy way
Double-click **`NutriScope.bat`**. It finds Python, installs any missing packages
(first run only), starts the server, and opens your browser at `http://localhost:8501`.
It also drops a **NutriScope** shortcut on your Desktop.

- **`NutriScope (silent).vbs`** — same thing, but with no console window (nice for demos).
- **`Stop NutriScope.bat`** — shuts the server down cleanly.

### Any OS — the manual way
```bash
pip install streamlit pandas numpy plotly scikit-learn
streamlit run app.py
```

### Launcher flags (`python run.py …`)
| Flag | Effect |
|---|---|
| `--stop` | Stop a running NutriScope server |
| `--port N` | Preferred port (auto-skips to the next free one if busy) |
| `--no-browser` | Start the server without opening a browser |
| `--fresh` | Ignore an existing session and start a new server |
| `--shortcut` | Just create the Desktop shortcut |

> **Leave the launcher window open** — closing it stops the app. Saving `app.py`
> auto-reruns the page (`runOnSave` is enabled in `.streamlit/config.toml`).

---

## 📖 Tutorial

### 1 · Get oriented
On first launch the app loads `nutrition.csv`, cleans it, and **seeds a sample
breakfast plate** so every tab has something to show. The strip of **metric cards**
at the top of Overview counts up as it loads. The **control desk** above the tabs
applies every change live — no "submit" button anywhere.

### 2 · Use the control desk
| Control | What it changes |
|---|---|
| **Report values per** | Show nutrients per 100 g, per labelled serving, or per custom grams |
| **Energy unit** | Switch every energy figure between kcal and kJ |
| **Palette / Compact / Motion / Entrance style** | Theme, density, and animation preferences |
| **Blank nutrient cells** | How blanks are handled: `zero` (not detected), `median`/`mean` (impute), `leave` (keep gaps). Energy & macros are never imputed — incomplete core records are dropped instead |
| **De-duplicate / Energy fence / Exclude extremes** | Duplicate removal and IQR-based outlier control |
| **🎲 Random plate / 🗑 Clear plate / ↺ Reset** | Rebuild a random balanced plate, empty the plate, or restore all defaults |

### 3 · Find and inspect a food (🔍 Food Explorer)
1. Type in the search box — try `egg`, `salmon`, or `bread`.
2. Narrow with **food groups**, the **energy range**, **minimum protein**,
   **maximum sodium**, or **branded only**. Sort by any nutrient.
3. Pick a row from the results table → the **detail panel** shows its full profile
   at your chosen portion size, an energy-split pie, and %DV bars.
4. Set a portion in grams and press **＋ Add to plate**
   (or **⇄ Swap** to replace the plate's first item, keeping its weight).

### 4 · Build your plate (🍽️ My Plate)
- **Edit grams** directly in the table, or in the per-item rows below it.
- **Reorder** by dragging rows in the drag list and pressing **Apply order**,
  by typing new **Order** numbers in the table, or with the ↑ ↓ buttons.
- **Remove** items with ✕, or tick **Pick** on several rows and use **Delete picked**.
- **↶ Undo** reverses your last action (up to 25 steps).
- **Save a view** (e.g. "Breakfast") and **Load / Overwrite / Delete** it later.
  Views live in server memory for the session — export them as JSON to keep them.
- Read the results: **totals cards**, an energy-split pie, a per-item calorie bar,
  and **%DV bars** for every tracked nutrient. Anything over 100% DV gets flagged.
- **Export** the plate as CSV from the tab or the sidebar.

### 5 · Compare groups and rank foods (📈 Compare & Rank)
1. Select nutrients → grouped bar chart of **average composition per food group**.
2. Pick one nutrient for the **box plot** to see spread and outliers per group.
3. **Rank** any nutrient highest/lowest, show 5–30 foods, and add the top result
   straight to your plate.
4. Use the **scatter** to explore any two nutrients (colour by group or branded),
   and check the **protein-density frontier** for lean, protein-rich picks.

### 6 · Train and interrogate the model (🤖 Model Lab)
1. The default features (protein, carbohydrate, fat, alcohol, fiber) already give
   **R² ≈ 0.99**. Adjust the test fraction and seed if you like.
2. Open the **feature-set ablation** chart: sodium + cholesterol ≈ 0.01 → +fat ≈ 0.64 →
   full macros ≈ 0.99. The model gets good exactly when it's given the nutrients
   that actually carry energy.
3. Check the **coefficient chart** — fitted values land near **4 / 4 / 9 / 7 kcal/g**,
   the Atwater factors. The model rediscovers the nutrition rule from raw data.
4. Scroll to **Predict a custom composition**, enter macro amounts, press
   **🔮 Predict energy**, and compare the model against the Atwater calculation —
   plus the five closest real foods in the table.

### 7 · Inspect the data itself (🧬 Data & Schema)
- The **schema table** shows every column's assigned nutrient, unit, confidence,
  missing %, and a sample value. Wrong mapping? Use **Remap a column**.
- The **Atwater check** plots labelled energy vs 4P + 4C + 9F + 7A — points hug the
  y = x line when the mapping is right.
- The **mass-balance check** confirms fat + carbs + protein + water + ash (+ alcohol)
  sums to ≈ 100 g per 100 g of food. Two independent physical proofs.
- Toggle **Expose unlabelled fields** on the control desk to inspect columns whose
  identity couldn't be verified (they're excluded from all analysis until mapped).

### 8 · Export and reset
The **sidebar** has: dataset picker (if several CSVs are present), downloads for the
**cleaned dataset**, **column schema (JSON)**, and **current plate (CSV)**, plus a
session summary and **↺ Reset everything**.

---

## 🧠 The science bit

Calories aren't an independent property of food — they're derived from macronutrient
mass via the **Atwater factors**: 4 kcal/g for protein and carbohydrate, 9 kcal/g for
fat, 7 kcal/g for alcohol. NutriScope uses this twice:

1. **As validation** — the schema is only trusted if labelled energy matches the
   computed Atwater energy and the proximate components sum to ~100 g.
2. **As the ML payoff** — a plain Linear Regression, given the right features,
   recovers those same coefficients from data alone.

## 🔧 Under the hood

The source CSV has a header row (with a few misspelt names) and units glued to the numbers
(`3.6 g`, `289.00 mg`, `33.00 IU`). The app:

1. Maps headers to nutrients, preferring measured fat columns over rounded label ones
2. Parses values and units with vectorised regex, normalising mg/mcg → canonical units
3. De-duplicates, handles blanks per your chosen strategy, drops incomplete core records
4. Infers food groups and brands from item names
5. Verifies the mapping with the Atwater and mass-balance checks before any chart renders

## 📁 Project structure

```
Nutritional-Analysis/
├── app.py                  # the entire dashboard (single file)
├── nutrition.csv           # USDA-derived composition table, 8,000+ foods
├── run.py                  # smart launcher (deps, port, browser, shortcut)
├── NutriScope.bat          # double-click start (Windows)
├── Stop NutriScope.bat     # clean shutdown
├── NutriScope (silent).vbs # start with no console window
├── .streamlit/config.toml  # theme + auto-rerun on save
├── .gitignore
└── README.md
```

Optional: `pip install streamlit-lottie` and drop a Lottie JSON into `assets/`
to replace the built-in animated ornament. Entrance animations (animate.css) and
count-up metrics load from CDN with built-in fallbacks when offline.

## Animation credits

[canvas-confetti](https://github.com/catdad/canvas-confetti) (ISC) and [vanilla-tilt.js](https://github.com/micku7zu/vanilla-tilt.js) (MIT), loaded from jsDelivr.

## 🩺 Troubleshooting

| Symptom | Fix |
|---|---|
| "No CSV found" | Put `nutrition.csv` in the same folder as `app.py` |
| Loads the wrong dataset | Several CSVs present — pick the right one in the sidebar |
| Port 8501 busy | The launcher automatically uses the next free port |
| Browser didn't open | Visit `http://localhost:8501` manually |
| Website stopped working | The launcher window was closed — relaunch `NutriScope.bat` |
| First run is slow | It's installing dependencies; later runs are fast |
| "Python not found" | Install from python.org and tick *Add python.exe to PATH* |
| Saved views disappeared | They live in server memory — export views as JSON to keep them |

## 📦 Requirements

Python 3.10+ · `streamlit` · `pandas` · `numpy` · `plotly` · `scikit-learn`
(optional: `streamlit-lottie`)
