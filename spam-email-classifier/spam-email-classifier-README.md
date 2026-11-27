# Spam Email Classifier (LSTM)

A deep learning Natural Language Processing (NLP) model built with Python and TensorFlow/Keras to classify emails as **Spam** or **Ham** (not spam).

## Project Overview
* **Dataset:** `spam_ham_dataset.csv` (5,171 total emails, downsampled to 2,998 balanced samples).
* **Preprocessing:** Removed `"Subject"` headers, stripped punctuation, filtered English stopwords with NLTK, and visualized frequent terms using WordClouds.
* **Model Architecture:** Sequential Neural Network featuring an **Embedding** layer, an **LSTM** (Long Short-Term Memory) layer, and **Dense** classification layers.
* **Performance:** Achieved **~95.8% accuracy** on the test set using `EarlyStopping` and `ReduceLROnPlateau` callbacks.

## Libraries Used
* `tensorflow` / `keras`
* `pandas` & `numpy`
* `nltk` & `wordcloud`
* `scikit-learn`
* `matplotlib` & `seaborn`

## How to Run
1. Open the `.ipynb` notebook in **Google Colab** or **Jupyter Notebook**.
2. Ensure `spam_ham_dataset.csv` is in your working directory (or update the file path in Cell 2).
3. Run all cells sequentially to preprocess the text, train the LSTM model, and view accuracy plots.
