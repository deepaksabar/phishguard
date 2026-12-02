# PhishGuard – Phishing & Malicious URL Detection

PhishGuard is a machine learning-based web application that detects potentially malicious and phishing URLs. I developed this project using Python, Flask, JavaScript, Scikit-learn and XGBoost.

The main idea behind this project is to identify suspicious URLs by examining their structure and characteristics without actually opening the websites. This makes the scanning process faster and avoids sending submitted URLs to external services.

I experimented with nine different machine learning algorithms and compared their performance to identify the best-performing model. The application also provides a dashboard where users can view individual model predictions, compare evaluation metrics and understand which URL characteristics influenced a prediction.

![PhishGuard Scanner](docs/scanner.png)

## Features

- **Nine Machine Learning Models:** Includes Logistic Regression, Linear SVM, Decision Tree, Random Forest, Extra Trees, HistGradientBoosting, AdaBoost, XGBoost and MLP Classifier.
- **48 URL Features:** Extracts information such as URL length, hostname characteristics, suspicious keywords, special characters, encoding patterns and domain-related signals.
- **Model Comparison:** Evaluates all nine models using accuracy, precision, recall, F1-score and ROC-AUC.
- **Prediction Explanation:** Displays model votes, confidence scores, consensus, suspicious signals and important URL features.
- **Analytics Dashboard:** Includes model comparisons, ROC curves, confusion matrices, feature importance and scan statistics.
- **Batch URL Scanning:** Supports scanning up to 50 URLs in one API request.
- **REST API:** Provides endpoints for URL prediction, batch scanning, model information and analytics.
- **Security:** Includes URL validation, request-size limits, rate limiting and security headers.
- **Privacy:** URLs are analyzed locally without fetching website content or using external reputation APIs.

## How the Application Works

PhishGuard follows a simple workflow:

1. The user enters a URL in the web interface.
2. The Flask backend validates and normalizes the URL.
3. The feature extraction module calculates 48 characteristics.
4. All nine trained machine learning models analyze the extracted features.
5. XGBoost provides the production prediction because it achieved the best F1-score in the current evaluation.
6. The other eight models provide additional predictions for comparison.
7. The application displays the final result, model agreement, risk signals and feature information.

### System Architecture

```text
             User
              |
              v
       Web Interface
       (HTML / CSS / JS)
              |
              v
        Flask REST API
              |
              v
        URL Validation
              |
              v
     Feature Extraction
        (48 Features)
              |
              v
     Machine Learning Models
              |
     +--------+--------+
     |                 |
     v                 v
  XGBoost         Other 8 Models
     |                 |
     +--------+--------+
              |
              v
       Prediction Result
              |
              v
      Dashboard & Analytics
```

## Machine Learning Models

I trained and evaluated nine classification algorithms using the same feature dataset.

The model with the highest F1-score is selected as the primary prediction model. Other models are also retained to provide a comparison of their predictions.

| Model | Purpose |
|---|---|
| Logistic Regression | Baseline classification |
| Linear SVM | Separates URL feature patterns |
| Decision Tree | Rule-based classification |
| Random Forest | Ensemble classification |
| Extra Trees | Randomized tree ensemble |
| HistGradientBoosting | Gradient boosting |
| AdaBoost | Adaptive boosting |
| XGBoost | Primary prediction model |
| MLP Classifier | Neural network classification |

## Model Evaluation Results

The current training run uses 141,874 URLs, containing 70,937 benign URLs and 70,937 phishing URLs.

The dataset is divided into an 80/20 training and testing split.

### Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| XGBoost | 94.69% | 95.84% | 93.43% | 94.62% | 98.70% |
| Gradient Boosting | 94.55% | 95.49% | 93.52% | 94.49% | 98.66% |
| MLP Classifier | 94.26% | 95.71% | 92.68% | 94.17% | 98.44% |
| Random Forest | 90.73% | 93.90% | 87.13% | 90.39% | 97.08% |
| Decision Tree | 90.20% | 92.90% | 87.06% | 89.88% | 95.06% |
| AdaBoost | 89.88% | 91.66% | 87.75% | 89.66% | 96.36% |
| Extra Trees | 86.36% | 93.51% | 78.14% | 85.14% | 94.36% |
| Logistic Regression | 84.95% | 89.34% | 79.37% | 84.06% | 93.00% |
| Linear SVM | 84.41% | 88.82% | 78.73% | 83.47% | 92.49% |

**Best-performing model: XGBoost**

- Accuracy: 94.69%
- Precision: 95.84%
- Recall: 93.43%
- F1-score: 94.62%
- ROC-AUC: 98.70%

The model was also evaluated using a domain-disjoint test split, where domains in the testing dataset were not present in the training dataset.

Domain-disjoint results:

- Accuracy: 93.42%
- F1-score: 92.89%
- ROC-AUC: 98.23%

These results provide an additional check of how well the model generalizes to previously unseen domains.

**Note:** These are benchmark results on the prepared dataset, not a guarantee of performance on real-world traffic. The dataset is balanced, whereas real-world phishing traffic has a different distribution.

## URL Feature Extraction

The application extracts 48 manually engineered features from each URL.

| Feature Group | Examples | Count |
|---|---|---:|
| Structure | URL length, hostname length, dots, hyphens, digits and path depth | 19 |
| Host | IP address, port, subdomains, TLD and punycode | 13 |
| Obfuscation | URL encoding, @ symbol, double slashes and embedded URLs | 7 |
| Content | Suspicious keywords, brand names and dangerous extensions | 8 |
| Reputation | Official brand domain signal | 1 |

These features are passed to the trained models for classification.

The feature extraction implementation is available in `ml/features.py`.

## Project Screenshots

| URL Scanner | Analytics Dashboard |
|---|---|
| ![Scanner](docs/scanner.png) | ![Analytics](docs/analytics.png) |

## Technologies Used

**Backend**
- Python
- Flask
- REST API

**Machine Learning**
- Scikit-learn
- XGBoost
- NumPy
- Pandas
- Joblib

**Frontend**
- HTML
- CSS
- Vanilla JavaScript
- SVG Charts

**Testing**
- Python unittest

## Project Structure

```text
phishguard/
│
├── app.py
├── config.py
├── scan_store.py
│
├── ml/
│   ├── features.py
│   ├── registry.py
│   ├── train.py
│   ├── predictor.py
│   └── explain.py
│
├── data/
│   ├── prepare_dataset.py
│   ├── collect_modern_benign.py
│   ├── raw/
│   ├── processed/
│   └── artifacts/
│
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   ├── common.js
│   │   ├── scanner.js
│   │   └── analytics.js
│   └── favicon.svg
│
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── analytics.html
│   ├── 404.html
│   └── 500.html
│
├── tests/
├── docs/
├── requirements.txt
├── README.md
└── LICENSE
```

## Installation and Setup

### Requirements

- Python 3.12 or newer (Python 3.14.5 was used for the current tested run).
- pip
- Git

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd phishguard
```

Replace the repository URL with your actual GitHub repository URL.

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the Dataset

```bash
python -m data.prepare_dataset
```

This command downloads the required public datasets, cleans the URLs, removes ambiguous domains, extracts features and prepares a balanced dataset.

### 5. Train the Models

```bash
python -m ml.train
```

The training process evaluates all nine models and saves the trained models and evaluation results inside `data/artifacts/`.

For a quicker test:

```bash
python -m ml.train --quick
```

### 6. Start the Application

```bash
python app.py
```

Open the following address in your browser:

http://127.0.0.1:5000

## API Documentation

PhishGuard provides REST API endpoints for URL scanning and analytics.

### 1. Predict a URL

**Endpoint:**

`POST /api/predict`

Example:

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
-H "Content-Type: application/json" \
-d "{\"url\":\"http://paypal.com.secure-login.xyz/verify/account\"}"
```

The response contains:

- URL assessment
- Risk score
- Confidence
- Active prediction model
- Model consensus
- Individual model predictions
- Suspicious URL signals
- Feature contributions
- Recommendations
- Processing time

### 2. Batch URL Scanning

**Endpoint:**

`POST /api/batch`

Example:

```json
{
  "urls": [
    "https://www.paypal.com/signin",
    "http://example.com"
  ]
}
```

The endpoint supports a maximum of 50 URLs per request.

### 3. Other API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Application health status |
| GET | `/api/models` | Model evaluation information |
| GET | `/api/analytics` | Analytics and model metadata |
| GET | `/api/stats` | Scan statistics |
| GET | `/api/examples` | Example URLs |
| GET | `/analytics` | Analytics dashboard |

## Testing

The project includes automated tests for URL validation, feature extraction, API responses, security headers, batch scanning and application behaviour.

Run the test suite using:

```bash
python -m unittest discover -s tests -t . -v
```

The test suite contains 48 tests.

API tests requiring trained model artifacts are skipped automatically if those artifacts are unavailable.

## Security and Privacy

Security was an important consideration while developing this application.

Some of the implemented protections include:

- **No URL fetching:** The application analyzes URL strings without opening external websites.
- **URL validation:** Only HTTP and HTTPS URLs are accepted, with hostname, port and length validation.
- **Rate limiting:** Limits requests to 120 per minute per client key.
- **Batch restrictions:** Maximum 50 URLs per batch request.
- **Security headers:** Includes Content Security Policy, X-Frame-Options and other protective headers.
- **Local scan history:** Stores scan information locally using JSONL with a 500-entry history window.
- **No external API dependency:** URL scanning does not depend on third-party reputation services.

## Limitations

Although PhishGuard can identify many suspicious URL patterns, it has some limitations.

- It only analyzes URL characteristics and cannot inspect the actual webpage.
- It does not check DNS reputation, TLS certificates, WHOIS information or redirect chains.
- A carefully designed phishing URL may look similar to a legitimate URL.
- Dataset quality and changing phishing techniques can affect model performance.
- The balanced dataset does not represent the actual distribution of benign and phishing URLs on the internet.
- The current Flask development server is intended for local development, not direct production deployment.

PhishGuard is an educational and portfolio project. It should not be considered a replacement for professional security solutions.

## Dataset Sources and References

The dataset was prepared using the following public sources:

1. **PhiUSIIL Phishing URL Dataset – UCI Machine Learning Repository**  
   https://doi.org/10.1016/j.cose.2023.103545

2. **Phishing URLs and Benign URLs – Mitake**  
   https://huggingface.co/datasets/Mitake/PhishingURLsANDBenignURLs

3. **Phishing.Database**  
   https://github.com/Phishing-Database/Phishing.Database

4. **Majestic Million**  
   https://majestic.com/reports/majestic-million

The processed dataset contains 141,874 URLs after cleaning, deduplication and balancing.

Please retain the original dataset attribution and follow the applicable upstream dataset licenses when reusing the processed data.

## What I Learned

While developing PhishGuard, I gained practical experience in:

- Building machine learning classification pipelines.
- Extracting and selecting meaningful features from URL data.
- Training and comparing multiple ML algorithms.
- Evaluating models using different performance metrics.
- Integrating machine learning models with a Flask backend.
- Developing REST APIs and connecting them to a frontend.
- Creating visual dashboards using JavaScript and SVG.
- Applying basic web application security practices.
- Writing automated tests for backend functionality.

## Future Improvements

Some improvements I would like to explore in future versions:

- Add webpage-content analysis in an isolated environment.
- Experiment with deep learning approaches.
- Improve detection of newly emerging phishing patterns.
- Add more diverse and regularly updated datasets.
- Evaluate models on more realistic, imbalanced traffic.
- Improve deployment and monitoring for larger workloads.

## License

The source code is licensed under the MIT License. Dataset licenses remain subject to their original terms.

---

**PhishGuard – Phishing & Malicious URL Detection**


Thanks for visiting! ❤️