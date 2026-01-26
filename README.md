# AIDAMS ML Challenge - Academic Competition Report

## Overview

This repository contains a comprehensive machine learning solution for the AIDAMS ML Challenge Kaggle competition. The project includes both a detailed Jupyter notebook and a LaTeX scientific report (PDF format).

## Project Structure

```
PROJECT_MACHINE_LEARNING/
├── kaggle_competition.ipynb  # Main Jupyter notebook with complete ML pipeline
├── generate_submission.py     # Standalone script to generate submission.csv
├── report.tex                # LaTeX source for scientific report
├── report.pdf                # Compiled PDF report (generate with compile_report.sh)
├── requirements.txt          # Python package dependencies
├── compile_report.sh         # Script to compile LaTeX report
└── README.md                 # This file
```

## Report Formats

The project provides two report formats to meet academic requirements:

### 1. Jupyter Notebook (`kaggle_competition.ipynb`)
- **Format**: Interactive notebook with markdown explanations and executable code
- **Best for**: Interactive exploration, code execution, and detailed analysis
- **Includes**: All code, visualizations, and explanations in one document

### 2. LaTeX Scientific Report (`report.tex` / `report.pdf`)
- **Format**: Professional academic PDF report
- **Best for**: Formal submission, printing, and academic presentation
- **Includes**: Complete documentation of methodology, results, and model card

## Quick Start

### Running the Notebook

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Open the notebook:
```bash
jupyter notebook kaggle_competition.ipynb
```

3. Execute cells in order to reproduce all results

### Generating Submission File

To quickly generate a new submission file without running the entire notebook:

```bash
python generate_submission.py
```

This script will:
- Load training and test data
- Apply complete preprocessing pipeline
- Train Random Forest model with optimal hyperparameters
- Generate predictions on test set
- Save to `submission.csv`

**Note**: The script uses the same preprocessing and model configuration as the notebook, ensuring consistency.

### Compiling the LaTeX Report

1. Ensure LaTeX is installed (e.g., TeX Live, MiKTeX, or MacTeX)

2. Compile the report:
```bash
chmod +x compile_report.sh
./compile_report.sh
```

Or manually:
```bash
pdflatex report.tex
pdflatex report.tex  # Run twice for proper references
```

3. The PDF will be generated as `report.pdf`

## Report Contents

Both formats include:

### Required Sections

- ✅ **Data Preprocessing Stage**: Complete pipeline documentation
- ✅ **Feature Extraction**: Detailed feature engineering with domain justification
- ✅ **Model Descriptions**: Theoretical foundations of all tested models
  - Logistic Regression
  - Random Forest
  - Gradient Boosting
- ✅ **Cross-Validation Protocol**: Detailed k-fold CV methodology
- ✅ **Results and Figures**: Comprehensive performance analysis
- ✅ **Detailed Discussion**: Results interpretation and analysis
- ✅ **Interpretability**: Feature importance and decision path analysis
- ✅ **Limitations and Bias**: Comprehensive bias analysis
- ✅ **Model Card**: Following arXiv:1810.03993 format

## Model Performance

**Final Model**: Random Forest Classifier
- **Validation Accuracy**: 82.75%
- **Hyperparameters**: 
  - n_estimators: 200
  - max_depth: 20
  - min_samples_split: 5

## Key Features

- **Comprehensive EDA**: Detailed exploratory data analysis
- **Systematic Preprocessing**: Data cleaning, encoding, and scaling
- **Feature Engineering**: 5 engineered features based on domain knowledge
- **Multiple Models**: Baseline comparison and hyperparameter tuning
- **Academic Documentation**: Detailed explanations throughout
- **Reproducible Research**: Fixed random seeds and clear documentation
- **Model Card**: Complete transparency and ethical considerations

## Dependencies

See `requirements.txt` for complete list. Main dependencies:
- numpy, pandas
- scikit-learn
- matplotlib, seaborn
- jupyter

## Data Setup

1. Download competition data from [Kaggle AIDAMS ML Challenge](https://www.kaggle.com/competitions/aidamsmlchallenge/data)
2. Place data files in `aidamsmlchallenge/` directory:
   - `train.csv`
   - `test.csv`
   - `sample_submission.csv`

## Notes

- All random seeds are set to 42 for reproducibility
- The notebook and report contain identical information in different formats
- The LaTeX report is recommended for formal academic submission
- The notebook is recommended for interactive exploration and code execution

## License

Academic project for AIDAMS ML Challenge.
