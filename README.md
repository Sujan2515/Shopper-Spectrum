# Shopper Spectrum

Shopper Spectrum is an ML-powered e-commerce application that uses RFM analysis and K-Means clustering for customer segmentation and item-based collaborative filtering for personalized product recommendations. Built with Python and Streamlit.

## Features

- Customer segmentation using Recency, Frequency, and Monetary (RFM) analysis.
- K-Means clustering to identify customer groups.
- Item-based collaborative filtering using cosine similarity.
- Streamlit interface for product recommendations and customer profile prediction.

## Project Structure

```
Shopper-Spectrum/
├── Shopper_Spectrum.ipynb
├── app.py
├── online_retail.csv
├── kmeans_model.pkl
├── rfm_scaler.pkl
├── cluster_mapping.pkl
├── product_similarity_df.pkl
├── requirements.txt
└── README.md
```

## Setup

1. Clone this repository:
   ```bash
   git clone https://github.com/Sujan2515/Shopper-Spectrum.git
   cd Shopper-Spectrum
   ```

2. Create and activate a Python environment (Python 3.10 recommended).

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Run the application:
   ```bash
   streamlit run app.py
   ```

The four saved model artifacts must be located in the same directory as `app.py`.

## Notes

- The dataset and model artifacts are not included in this initial repository setup. Add the project files before running the application.
- Do not commit credentials, API keys, virtual environments, cache folders, or temporary files.
