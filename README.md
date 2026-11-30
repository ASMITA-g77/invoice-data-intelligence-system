# Invoice Data Intelligence System

An end-to-end Machine Learning project for invoice analysis, freight prediction, and anomaly detection using statistical learning and business-rule validation.

## Overview

The **Invoice Data Intelligence System** aims to improve invoice analysis by combining machine learning models with business logic to identify potentially suspicious transactions and support invoice review.

The system includes two major components:

1. **Freight Prediction** – Predicts freight-related values using a trained machine learning model.
2. **Hybrid Invoice Anomaly Detection** – Combines Isolation Forest with business-rule validation to identify invoices that require further investigation.

## Key Features

### 1. Freight Prediction
- Uses a trained regression model for freight prediction.
- Accepts invoice dollar value as an input.
- Loads the trained model for making predictions.

### 2. Hybrid Anomaly Detection

The system combines two independent detection approaches:

**Isolation Forest**
- Uses an unsupervised machine learning algorithm.
- Identifies statistically unusual invoice patterns.

**Business-Rule Detection**
- Applies predefined business conditions.
- Checks invoice-related discrepancies and unusual patterns.

### 3. Consensus-Based Review Mechanism

The system uses a strict consensus rule to reduce unnecessary anomaly flags.

An invoice is marked for review only when **both detection methods identify it as anomalous**.

```python
Consensus_Anomaly = IF_Anomaly & Rule_Anomaly

Review_Required = Consensus_Anomaly
```

This ensures that an invoice flagged by only one detection method is not automatically added to the final review queue.

### 4. Invoice Review Output
- Identifies invoices requiring review.
- Generates a consensus-based flagged invoice dataset.
- Exports flagged records to CSV for further analysis.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Model Persistence | Joblib |
| Database | SQLite |
| Testing | Pytest |
| Development Environment | VS Code, Jupyter Notebook |

## Project Structure

```text
invoice-data-intelligence-system/
│
├── artifacts/
│   └── Trained models and generated outputs
│
├── src/
│   ├── components/
│   │   └── Data processing and transformation
│   │
│   └── pipelines/
│       └── Prediction and anomaly detection
│
├── test/
│   ├── test_prediction.py
│   ├── test_anomaly_detection.py
│   └── test_hybrid.py
│
├── notebooks/
│   └── Exploratory analysis and experimentation
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

*Note: Adjust the folder names above if your actual repository structure differs.*

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/ASMITA-g77/invoice-data-intelligence-system.git
```

### 2. Navigate to the project directory

```bash
cd invoice-data-intelligence-system
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## Running Tests

The project uses Pytest to validate prediction functionality, anomaly detection, and hybrid consensus logic.

Run all tests using:

```bash
python -m pytest -v
```

## Anomaly Detection Workflow

```text
             Invoice Data
                   |
                   v
          Data Preprocessing
                   |
          -------------------
          |                 |
          v                 v
    Isolation Forest   Business Rules
          |                 |
          v                 v
     IF Anomaly        Rule Anomaly
          |                 |
          --------+---------
                  |
                  v
          Consensus Validation
                  |
                  v
       Both Methods Flagged?
                  |
                  v
          Review Required
                  |
                  v
          Export Flagged
           Invoices to CSV
```

## Project Objectives

- Apply machine learning to practical invoice analysis.
- Combine unsupervised learning with business-rule validation.
- Build a consensus-based anomaly detection mechanism.
- Organize prediction and detection functionality into reusable pipelines.
- Validate important system functionality through automated testing.

## Future Improvements

- Add duplicate invoice detection with dedicated validation.
- Develop an interactive invoice monitoring dashboard.
- Integrate automated invoice data ingestion.
- Improve anomaly explanations and risk scoring.
- Add model performance monitoring and evaluation reports.
- Deploy the system as an accessible web application.

## Author

**Asmita Shinde**

AI & Data Science Engineering Student

[GitHub Profile](https://github.com/ASMITA-g77)

---

*This project was developed as a practical application of machine learning, data processing, and software engineering concepts.*
