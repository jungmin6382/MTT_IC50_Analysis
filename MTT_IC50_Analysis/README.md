# MTT IC50 Analysis using Python

## Overview

This project provides an automated workflow for processing MTT assay data and estimating **IC50 values** using a **Four-Parameter Logistic (4PL) model**.

The script calculates cell viability from raw absorbance data, performs nonlinear curve fitting, and visualizes the dose-response relationship.

---

## Features

* Cell viability calculation from MTT assay data
* Baseline normalization (0 μM control)
* Four-Parameter Logistic (4PL) curve fitting
* IC50 estimation
* Hill slope estimation
* Data visualization with dose-response curve
* Automatic graph generation

---

## Project Structure

```text
MTT_IC50/
│
├── README.md
├── requirements.txt
├── mtt.py
├── mtt.xlsx
└── ic50_scipy.png
```

---

## Requirements

```
numpy
pandas
matplotlib
scipy
lmfit
openpyxl
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Usage

Run the analysis script:

```bash
python mtt.py
```

The program automatically:

1. Loads the MTT assay data
2. Calculates cell viability
3. Fits a 4PL dose-response model
4. Estimates IC50
5. Generates the result figure

---

## Method

Cell viability is calculated as:

[
Viability (%) = \frac{Sample}{Control} \times 100
]

The dose-response curve is modeled using the Four-Parameter Logistic (4PL) equation:

[
Y = Bottom + \frac{Top-Bottom}{1+\left(\frac{X}{IC50}\right)^{Hill}}
]

where:

* **Top** : Maximum response
* **Bottom** : Minimum response
* **IC50** : Half maximal inhibitory concentration
* **Hill** : Hill slope

---

## Example Result

![IC50 Result](ic50_scipy.png)

---

## Author

This project was developed as a personal study project for learning **Python-based bioinformatics and experimental data analysis**.

The code demonstrates automated processing of MTT assay data, nonlinear regression, IC50 estimation, and scientific visualization.
