# Graph-Hybrid Fraud Detection Lab

## Overview
This repository is a research prototype for financial fraud detection using **hybrid anomaly detection + graph-based behavioral features**.

It studies whether combining:
- unsupervised anomaly detection (Isolation Forest)
- graph-inspired behavioral features (account–merchant interaction structure)
- supervised classification calibration

can improve fraud risk scoring.

## Core idea
Fraud is often relational, not purely transactional. This project simulates a lightweight transaction network and extracts graph-like features (degree, frequency, repetition patterns) to enhance detection.

## Models
- Baseline: Isolation Forest (unsupervised anomaly detection)
- Improved: Hybrid model (Isolation Forest score + Logistic Regression classifier)

## Run
```bash
python experiments/run_experiment.py
```

## Output
- metrics.json
- ROC / PR curves
- anomaly score distributions

## Disclaimer
This is a research prototype using synthetic data.
