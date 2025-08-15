# News Article Crawler and Classifier 📰

This project is a Python-based web crawler that scrapes news articles from multiple websites and classifies them into categories using a pre-trained Artificial Neural Network (ANN) model. It avoids the long training times of complex models like BERT by using a simpler deep learning approach with pre-trained word embeddings.

---

## 🧐 How it Works

The project pipeline is divided into two main stages:

### 🕸️ Crawling and Scraping
The `crawler.py` script navigates to the homepages of several news websites, including **Times of India**, **Hindustan Times**, **India Today**, **Deccan Herald**, **NDTV**, and **Indian Express**. It uses the `Beautiful Soup` library to find and extract article URLs, and then scrapes the text content from each article. Specialized functions are used for each website to handle different HTML structures.

### 🧠 Classification
The scraped text is categorized using a pre-trained PyTorch ANN model. The model's weights and configuration are loaded from local files, eliminating the need for retraining. The classification process involves:
* **Text Vectorization**: Converting the article text into a numerical format by averaging pre-trained Word2Vec embeddings.
* **Prediction**: Feeding the resulting vector into the ANN model to get a predicted category.
* **Rule-based Filtering**: A special rule is included to identify and categorize boilerplate "news desk" information as `'General/Metadata'` to ensure a cleaner output.

---

## 🚀 Getting Started

### Prerequisites

To run this project, ensure you have the following installed on your system:
* **Python 3.x**
* **Pip** (Python package installer)

### Installation

1.  Clone this repository or download all the project files.
2.  Install the necessary Python libraries.
    ```bash
    pip install requests beautifulsoup4 torch gensim scikit-learn pandas numpy
    ```

### Model & Data Setup

This project requires a few external files to run the classification model locally.

1.  **Download the Pre-trained Word2Vec Model**:
    The model uses Google's pre-trained Word2Vec embeddings. Download the compressed file named `GoogleNews-vectors-negative300.bin.gz` from an online source, unzip it, and place the resulting `GoogleNews-vectors-negative300.bin` file in your project's root directory.

2.  **Download Model Weights and Configuration**:
    The trained model and its configuration must be placed in the project directory.
    * `simple_ann_model_weights.pth`: The PyTorch model's saved parameters.
    * `model_config.json`: A JSON file containing the model's architecture details.

3.  **Download the Training Data**:
    The script needs the original training dataset to correctly map numerical labels back to category names. Download `News_Category_Dataset_v3.json` and place it in the project's root directory.

---

## ▶️ How to Run

After setting up the prerequisites and downloading the necessary files, you can run the crawler from your terminal:
```bash
python crawler.py
