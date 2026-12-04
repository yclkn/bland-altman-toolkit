# Bland-Altman toolkit

This is an offline-first browser tool and zero-dependency Python CLI for Bland-Altman method agreement analysis, built in plain HTML, CSS, JavaScript, and the Python standard library. There is nothing to install.

## Data and privacy

The tool opens completely blank. Everything runs locally inside your browser, and nothing is sent to any server.

Use the optional demo button if you want to see how the plots and tables work before adding your own numbers. It makes up random synthetic pairs on the fly. Because none of that is real collected data, paste or upload your own paired measurements whenever you want an accurate local statistical breakdown.

## What it calculates

Both `stats-engine.js` and `bland_altman.py` compute the same agreement checks:

- Mean bias with a 95% confidence interval, plus the SD of differences
- 95% upper and lower limits of agreement with Bland and Altman (1999) 95% confidence intervals
- Paired t-test (t, df, and exact two-tailed p)
- Cohen's dz and Hedges' gz
- Proportional bias regression of differences on means
- Typical error (SEM) and MDC95
- ICC(2,1) for absolute agreement and ICC(3,1) for consistency
- Pearson r, shown for reference only because correlation is not agreement
- Skewness and kurtosis checks, with a small-sample warning when n is below 15

## Plots and exports

In the browser, the tool draws an interactive Bland-Altman plot and an identity scatter plot in SVG, with exports to SVG, PNG, CSV, and JSON.

## Project structure

- `index.html` holds the browser interface, inputs, SVG plots, and export controls.
- `stats-engine.js` handles the JavaScript statistical calculations.
- `bland_altman.py` is the Python CLI.
- `tests/stats-engine.test.mjs` runs the automated tests for the stats engine.
- `.gitignore` excludes local untracked files from Git.

## How to run it

Open `index.html` directly in your browser. If you would rather serve it locally, start a quick Python server from the project folder:

```bash
python3 -m http.server 8000
```

From the command line, run the Python CLI against your own CSV of paired measurements, or use the demo flag to generate 24 random synthetic pairs:

```bash
python3 bland_altman.py your_data.csv
python3 bland_altman.py --demo --n 24
```

Run the automated tests with Node:

```bash
node --test tests/stats-engine.test.mjs
```
