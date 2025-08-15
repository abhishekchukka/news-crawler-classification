import requests
from bs4 import BeautifulSoup
import re
from collections import defaultdict
import nltk
from urllib.parse import urljoin
import json
import torch
import torch.nn as nn
from gensim.models import KeyedVectors
import numpy as np
from sklearn.preprocessing import LabelEncoder
import pandas as pd
import logging
import random

# Set up basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- 1. Define the SimpleANN Model Class (Must be the same as in Colab) ---
class SimpleANN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleANN, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# --- 2. Load the Pre-trained Model, Config, and Word2Vec ---
# Load model configuration
try:
    with open('model_config.json', 'r') as f:
        model_config = json.load(f)
    num_labels = model_config['output_size']
except FileNotFoundError:
    logging.error("model_config.json not found. Please ensure it's in the same directory.")
    exit()

# Recreate the model with the stored configuration
model = SimpleANN(
    input_size=model_config['input_size'],
    hidden_size=model_config['hidden_size'],
    output_size=num_labels
)

# Load the model weights
try:
    model.load_state_dict(torch.load('simple_ann_model_weights.pth'))
    model.eval()  # Set model to evaluation mode
except FileNotFoundError:
    logging.error("simple_ann_model_weights.pth not found. Please ensure it's in the same directory.")
    exit()

# Load the Word2Vec model
try:
    word2vec_model = KeyedVectors.load_word2vec_format(
        'GoogleNews-vectors-negative300.bin', binary=True
    )
    embedding_dim = word2vec_model.vector_size
except FileNotFoundError:
    logging.error("GoogleNews-vectors-negative300.bin not found. Please download it and place it in the same directory.")
    exit()

# Function to get the average embedding for a text
def get_avg_embedding(text, model, embedding_dim):
    vectors = [model[word] for word in text.lower().split() if word in model]
    if vectors:
        return np.mean(vectors, axis=0)
    else:
        return np.zeros(embedding_dim)

# Recreate the LabelEncoder for category mapping
try:
    with open("News_Category_Dataset_v3.json", "r", encoding="utf-8") as f:
        full_data = [json.loads(line) for line in f]
    df = pd.DataFrame(full_data)
    le = LabelEncoder()
    le.fit_transform(df['category'])
    categories = le.inverse_transform(range(num_labels))
except FileNotFoundError:
    logging.error("News_Category_Dataset_v3.json not found. Cannot recreate LabelEncoder.")
    exit()

# --- 3. Update the Categorization Logic to use the ANN model ---
def categorize_text(text):
    """
    Categorizes a body of text using the pre-trained ANN model.
    Also, handles general/boilerplate text.
    """
    general_text_patterns = [
        "TOI News Desk", "TOI Business Desk", "TOI Sports Desk",
        "TOI Lifestyle Desk", "TOI Tech Desk", "TOI City Desk",
        "TOI World Desk", "TOI Entertainment Desk"
    ]
    if any(pattern in text for pattern in general_text_patterns):
        return 'General/Metadata'

    with torch.no_grad():
        avg_vec = get_avg_embedding(text, word2vec_model, embedding_dim)
        input_tensor = torch.tensor(avg_vec, dtype=torch.float32).unsqueeze(0)
        output = model(input_tensor)
        _, predicted_idx = torch.max(output, 1)
        category_label = categories[predicted_idx.item()]
        return category_label

# --- 4. The rest of the crawler functions are integrated here ---
user_agents = [
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.114 Safari/537.36',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:89.0) Gecko/20100101 Firefox/89.0',
]
headers = {
    'User-Agent': random.choice(user_agents),
    'Accept-Language': 'en-US,en;q=0.9',
    'Accept-Encoding': 'gzip, deflate, br',
    'Referer': 'https://www.google.com/',
    'Connection': 'keep-alive',
}

WEBSITES = {
    'timesofindia': 'https://timesofindia.indiatimes.com/',
    'hindustantimes': 'https://www.hindustantimes.com/',
    'indiatoday': 'https://www.indiatoday.in/',
    'deccanherald': 'https://www.deccanherald.com/',
    'ndtv': 'https://www.ndtv.com/',
    'indianexpress': 'https://indianexpress.com/section/india/',
}

# Generic functions from your original crawler
def find_article_links(site_name, url):
    logging.info(f"Finding article links for: {site_name}")
    article_links = []
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        link_elements = soup.select('figure a')
        for i in link_elements:
            if i.get('href'):
                full_url = urljoin(url, i['href'])
                article_links.append(full_url)
        return list(set(article_links))
    except requests.exceptions.RequestException as e:
        logging.error(f"Error finding links on {site_name}: {e}")
    return []

def scrape_article_page(url):
    logging.info(f"Scraping article: {url}")
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        text = soup.find_all('p')
        if text:
            return {'text': ' '.join([t.get_text() for t in text]), 'url': url}
        else:
            return {'text': soup.get_text(), 'url': url}
    except requests.exceptions.RequestException as e:
        logging.error(f"Error scraping {url}: {e}")
        return None

# Specific functions from crawler2
def find_article_links_for_hindustantimes(site_name, url):
    logging.info(f"Finding article links for: {site_name}")
    article_links = []
    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        selectors = ['a[data-story-id]', 'h3 a', 'h2 a', 'div.headingfour a']
        for selector in selectors:
            link_elements = soup.select(selector)
            for link in link_elements:
                href = link.get('href')
                if href and 'hindustantimes.com' in href and 'story' in href:
                    article_links.append(href)
    except requests.exceptions.RequestException as e:
        logging.error(f"Error finding links on {site_name}: {e}")
    return list(set(article_links))

def scrape_article_page_for_hindustantimes(url):
    logging.info(f"Scraping article: {url}")
    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        text = soup.find_all('p')
        if text and len(text) > 4:
            return {'text': ' '.join([t.get_text() for t in text[1:5]]), 'url': url}
        return None
    except requests.exceptions.RequestException as e:
        logging.error(f"Error scraping {url}: {e}")
        return None

def find_article_and_scrap_for_indianexpress(sitename, url):
    logging.info(f"Finding and scraping articles for: {sitename}")
    try:
        soup = BeautifulSoup(requests.get(url, headers=headers).text, 'html.parser')
        paragraphs = soup.select('div.img-context p')
        data_points = []
        for p in paragraphs:
            data_points.append({'text': p.get_text(strip=True), 'url': url})
        return data_points
    except requests.exceptions.RequestException as e:
        logging.error(f"Error finding and scraping for {sitename}: {e}")
        return []

def find_article_and_scrap_for_ndtv(sitename, url):
    logging.info(f"Finding and scraping articles for: {sitename}")
    try:
        soup = BeautifulSoup(requests.get(url, headers=headers).text, 'html.parser')
        paragraphs = soup.select('h3 a')
        data_points = []
        for p in paragraphs:
            data_points.append({'text': p.get_text(strip=True), 'url': url})
        return data_points
    except requests.exceptions.RequestException as e:
        logging.error(f"Error finding and scraping for {sitename}: {e}")
        return []

def find_article_links_for_deccan(site_name, url):
    logging.info(f"Finding article links for: {site_name}")
    article_links = []
    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        selectors = ['div a']
        for selector in selectors:
            link_elements = soup.select(selector)
            for link in link_elements:
                href = link.get('href')
                if href and href.startswith('http'):
                    article_links.append(href)
        return list(set(article_links))
    except requests.exceptions.RequestException as e:
        logging.error(f"Error finding links on {site_name}: {e}")
    return []

def scrape_article_page_for_deccan(url):
    logging.info(f"Scraping article: {url}")
    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        article_body = soup.select_one('h1.headline')
        if article_body:
            return {'text': article_body.get_text(strip=True), 'url': url}
        return None
    except requests.exceptions.RequestException as e:
        logging.error(f"Error scraping {url}: {e}")
        return None

def find_article_links_for_india_today_and_scrape_data(site_name, url):
    logging.info(f"Finding and scraping articles for: {site_name}")
    data = []
    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        paragraphs = soup.select('.B1S3_story__shortcont__inicf p')
        if paragraphs:
            for paragraph in paragraphs:
                data.append({'text': paragraph.text, 'url': url})
        return data
    except requests.exceptions.RequestException as e:
        logging.error(f"Error finding links on {site_name}: {e}")
        return []

def save_to_json(data, filename='categorized_news.json'):
    """
    Saves the categorized news data to a JSON file.
    """
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
    logging.info(f"Successfully saved data to {filename}")

def main():
    """
    Main function to run the crawler for all websites.
    """
    categorized_news = defaultdict(list)
    
    for site_name, url in WEBSITES.items():
        if site_name == 'timesofindia':
            links = find_article_links(site_name, url)
            for link in links:
                article = scrape_article_page(link)
                if article and article['text'].strip():
                    category = categorize_text(article['text'])
                    categorized_news['data'].append({'text': article['text'], 'url': article['url'], 'category': category})
        
        elif site_name == 'hindustantimes':
            links = find_article_links_for_hindustantimes(site_name, url)
            for link in links:
                article = scrape_article_page_for_hindustantimes(link)
                if article and article['text'].strip():
                    category = categorize_text(article['text'])
                    categorized_news['data'].append({'text': article['text'], 'url': article['url'], 'category': category})

        elif site_name == 'indianexpress':
            articles = find_article_and_scrap_for_indianexpress(site_name, url)
            for article in articles:
                if article and article['text'].strip():
                    category = categorize_text(article['text'])
                    categorized_news['data'].append({'text': article['text'], 'url': article['url'], 'category': category})

        elif site_name == 'ndtv':
            articles = find_article_and_scrap_for_ndtv(site_name, url)
            for article in articles:
                if article and article['text'].strip():
                    category = categorize_text(article['text'])
                    categorized_news['data'].append({'text': article['text'], 'url': article['url'], 'category': category})

        elif site_name == 'deccanherald':
            links = find_article_links_for_deccan(site_name, url)
            for link in links:
                article = scrape_article_page_for_deccan(link)
                if article and article['text'].strip():
                    category = categorize_text(article['text'])
                    categorized_news['data'].append({'text': article['text'], 'url': article['url'], 'category': category})
        
        elif site_name == 'indiatoday':
            articles = find_article_links_for_india_today_and_scrape_data(site_name, url)
            for article in articles:
                if article and article['text'].strip():
                    category = categorize_text(article['text'])
                    categorized_news['data'].append({'text': article['text'], 'url': article['url'], 'category': category})


    save_to_json(dict(categorized_news), 'categorized_news.json')
    
    print("\n--- Crawling and Saving Complete ---")
    print("The categorized news has been saved to 'categorized_news.json'")

if __name__ == '__main__':
    # You might need to run nltk.download() on your local machine if not already done
    # nltk.download('stopwords')
    # nltk.download('punkt')
    # nltk.download('wordnet')
    main()