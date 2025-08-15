# Import necessary libraries
import requests
from bs4 import BeautifulSoup
import random
import re
from collections import defaultdict
import nltk
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import logging
from urllib.parse import urljoin
import json # New import for saving to JSON file

# Set up basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


    

# Define the list of news websites to crawl
WEBSITES = {
    'timesofindia': 'https://timesofindia.indiatimes.com/',
    'hindustantimes': 'https://www.hindustantimes.com/',
    'indiatoday': 'https://www.indiatoday.in/',
    'deccanherald': 'https://www.deccanherald.com/',
    'ndtv': 'https://www.ndtv.com/',
    'indianexpress': 'https://indianexpress.com/section/india/',
    
}


# Initialize NLTK components for text processing
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    """
    Cleans and tokenizes text for categorization.
    """
    # Convert to lowercase
    text = text.lower()
    # Remove special characters and numbers
    text = re.sub(r'[^a-z\s]', '', text)
    # Tokenize the text
    tokens = word_tokenize(text)
    # Remove stopwords and perform lemmatization
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return tokens

user_agents = [
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.114 Safari/537.36',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:89.0) Gecko/20100101 Firefox/89.0',
    # Add more User-Agent strings here
]
headers = {
    'User-Agent': random.choice(user_agents),
    'Accept-Language': 'en-US,en;q=0.9',
    'Accept-Encoding': 'gzip, deflate, br',
    'Referer': 'https://www.google.com/', # Mimic a search engine referral
    'Connection': 'keep-alive',
}

def find_article_links(site_name, url):
    """
    Finds and returns a list of article URLs from the homepage.
    """
    logging.info(f"Finding article links for: {site_name}")
    article_links = []
    
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # NOTE: This part needs customization for each website.
        # This is a generic example. You need to find the specific CSS selectors for links.
        link_elements = soup.select('figure a')
        # links=[]
        # articles = []
        for i in link_elements:
            if i['href']:
                # print(i['href'])
                article_links.append(i['href'])
                # #logic to redirect to each of the url and extract data
                # article = scrape_article_page(i['href'])
                # if article:
                #     articles.append(article)
                # category=categorize_text(article['text'])
       
        return article_links

        # captions = soup.find_all('figcaption')
       
                
    except requests.exceptions.RequestException as e:
        logging.error(f"Error finding links on {site_name}: {e}")
        
    return list(set(article_links)) # Remove duplicates

def find_article_and_scrap_for_indianexpress(sitename,url):
    """
    Finds and scrapes articles from the Indian Express website.
    """
    logging.info(f"Finding articles for: {sitename}")
    soup = BeautifulSoup(requests.get(url, headers=headers).text, 'html.parser')
    paragraphs = soup.select('div.img-context p')
    # print(soup.prettify())
    data_points = []
    for p in paragraphs:
        data_points.append({'text': p.get_text(strip=True),'url': WEBSITES.get('indianexpress')})
    print(data_points)
    return data_points

def find_article_and_scrap_for_ndtv(sitename,url):
    """
    Finds and scrapes articles from the NDTV website.
    """
    logging.info(f"Finding articles for: {sitename}")
    print("ndtv one")
    soup = BeautifulSoup(requests.get(url, headers=headers).text, 'html.parser')
    print(soup.prettify())
    paragraphs = soup.select('h3 a')
    print(paragraphs)
    data_points = []
    for p in paragraphs:
        data_points.append({'text':p.get_text(strip=True),'url': WEBSITES.get('ndtv')})
    print(data_points)
    return data_points

def find_article_links_for_hindustantimes(site_name, url):
    """
    Finds and returns a list of article URLs from the homepage.
    """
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
                if href and href.startswith('http') and 'story' in href:
                    article_links.append(href)
        
        # Fallback to a broader search for links with a specific URL pattern
        if not article_links:
            for link in soup.find_all('a', href=True):
                href = link['href']
                # Check for a URL pattern that looks like a news article
                # e.g., contains a date-like structure or the word 'story'
                if re.match(r'https?:\/\/.*hindustantimes\.com\/.*-\d{10,}\.html$', href) or 'story' in href:
                    article_links.append(href)
        
    except requests.exceptions.RequestException as e:
        logging.error(f"Error finding links on {site_name}: {e}")
        
    return list(set(article_links)) # Remove duplicates and return
def find_article_links_for_deccan(site_name, url):
    """
    Finds and returns a list of article URLs from the homepage.
    """
    logging.info(f"Finding article links for: {site_name}")
    article_links = []
    
    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
    
        selectors = ['div a']
        
        for selector in selectors:
            link_elements = soup.select(selector)
            # print(link_elements)
            for link in link_elements:
                href = link.get('href')
                if href and href.startswith('http') :
                    article_links.append(href)
        
        # Fallback to a broader search for links with a specific URL pattern
        if not article_links:
            for link in soup.find_all('a', href=True):
                href = link['href']
                # Check for a URL pattern that looks like a news article
                # e.g., contains a date-like structure or the word 'story'
                if re.match(r'https?:\/\/.*hindustantimes\.com\/.*-\d{10,}\.html$', href) or 'story' in href:
                    article_links.append(href)
        print(len(article_links))
        
    except requests.exceptions.RequestException as e:
        logging.error(f"Error finding links on {site_name}: {e}")
        
    return list(set(article_links)) # Remove duplicates and return

def find_article_links_for_india_today_and_scrape_data(site_name, url):
    """
    Finds and returns a list of article URLs from the homepage.
    """
    logging.info(f"Finding article links for: {site_name}")
    data = []



    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        paragraphs = soup.select('.B1S3_story__shortcont__inicf p')

        if paragraphs:
            for paragraph in paragraphs:
                # print(paragraph.text)
                data.append(paragraph.text)
        else:
            print("No paragraph found.")
    
    
        
    except requests.exceptions.RequestException as e:
        logging.error(f"Error finding links on {site_name}: {e}")
        
def scrape_article_page(url):
    """
    Scrapes the full content from an individual article page.
    """
    logging.info(f"Scraping article: {url}")
    try:
        response = requests.get(url,headers=headers ,timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')

        # NOTE: This part is crucial and needs to be customized for each website.
        # Find the main container of the article body.
        # This is a placeholder for common selectors.
        article_body = soup.find('div')  or soup.find('div', id='article-content')
        
        if article_body:
            text = soup.find_all('p')
            # print(' '.join([t.get_text() for t in text]))
            return {'text': ' '.join([t.get_text() for t in text]), 'url': url}

    except requests.exceptions.RequestException as e:
        logging.error(f"Error scraping {url}: {e}")
        return None

def scrape_article_page_for_hindustantimes(url):
    """
    Scrapes the full content from an individual article page.
    """
    logging.info(f"Scraping article: {url}")
    try:
        response = requests.get(url,headers=headers ,timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')

        # NOTE: This part is crucial and needs to be customized for each website.
        # Find the main container of the article body.
        # This is a placeholder for common selectors.
        article_body = soup.find('div')  or soup.find('div', id='article-content')
        
        if article_body:
            text = soup.find_all('p')
            print(' '.join([t.get_text() for t in text[1:5]]))

            return {'text': ' '.join([t.get_text() for t in text[1:5]]), 'url': url}

    except requests.exceptions.RequestException as e:
        logging.error(f"Error scraping {url}: {e}")
        return None
def scrape_article_page_for_deccan(url):
    """
    Scrapes the full content from an individual article page.
    """
    logging.info(f"Scraping article: {url}")
    try:
        response = requests.get(url,headers=headers ,timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')

        # NOTE: This part is crucial and needs to be customized for each website.
        # Find the main container of the article body.
        # This is a placeholder for common selectors.
        #extract if any more links there
        
        selector=['h1.headline']
        for i in selector:
            article_body = soup.select(i)


            print(article_body)

        if article_body:
            return {'text': ' '.join([t.get_text() for t in article_body]), 'url': url}

    except requests.exceptions.RequestException as e:
        logging.error(f"Error scraping {url}: {e}")
        return None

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
        # Step 1: Find all potential article links
        # links = find_article_links(site_name, url)
        links=find_article_and_scrap_for_thehindu(site_name, url)
        print(links)
        for link in links:
            # Step 2: Scrape the full article page
            article = scrape_article_page_for_deccan(link)
            if article:
                # Step 3: Categorize based on the full body text
                category = categorize_text(f"{article['text']}")
                categorized_news['data'].append({'text': article['text'], 'url': article['url']})

    # Step 4: Save the categorized data to a JSON file
    save_to_json(dict(categorized_news), 'categorized_news_2.json')

    # Print a confirmation message
    print("\n--- Crawling and Saving Complete ---")
    print(f"The categorized news has been saved to 'categorized_news.json'")

if __name__ == '__main__':
    main()