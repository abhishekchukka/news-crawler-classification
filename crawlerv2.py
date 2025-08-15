# Import necessary libraries for Scrapy, NLP, and data handling
import scrapy
from scrapy.crawler import CrawlerProcess
from bs4 import BeautifulSoup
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
import json

# Set up basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')



# Define a simple keyword-based categorization using an NLP approach
# This is a basic form of text classification. A more advanced approach
# would involve a trained machine learning model.
CATEGORY_KEYWORDS = {
    'Politics': ['modi', 'government', 'parliament', 'election', 'minister', 'bjp', 'congress', 'pm', 'netanyahu', 'iran', 'putin', 'gandhi'],
    'Sports': ['cricket', 'football', 'ipl', 'dhoni', 'kohli', 'champions', 'score', 'match', 'team', 'ronaldo'],
    'Business': ['economy', 'market', 'stock', 'investor', 'finance', 'rbi', 'nse', 'sensex'],
    'Technology': ['tech', 'gadgets', 'ai', 'nasa', 'isro', 'cybersecurity', 'mobile', 'app', 'software'],
    'Entertainment': ['bollywood', 'movie', 'film', 'actor', 'cinema', 'star', 'director', 'music', 'taylor swift'],
    'Health': ['health', 'hospital', 'study', 'meditation', 'doctor', 'disease', 'wellness'],
    'Lifestyle': ['names', 'quotes', 'pomeranian', 'aquarium', 'zodiac', 'relationships', 'parenting', 'food', 'travel'] # Added a new category for more accurate classification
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

def categorize_text(text):
    """
    Categorizes a body of text based on predefined keywords.
    This is a rule-based NLP approach.
    """
    tokens = preprocess_text(text)
    
    # Check for keywords in the preprocessed text tokens
    for category, keywords in CATEGORY_KEYWORDS.items():
        if any(keyword in tokens for keyword in keywords):
            return category
    
    return 'General'

def save_to_json(data, filename='categorized_news.json'):
    """
    Saves the categorized news data to a JSON file.
    """
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
    logging.info(f"Successfully saved data to {filename}")

class NewsSpider(scrapy.Spider):
    """
    A Scrapy spider to crawl news websites, extract article content,
    and categorize it using NLP.
    """
    name = 'news_crawler'
    
    start_urls = [
        'https://timesofindia.indiatimes.com/',
        # Add other websites here once you've found their specific selectors
    ]
    
    categorized_news = defaultdict(list)

    def parse(self, response):
        """
        Parses the homepage to find links to individual articles.
        """
        logging.info(f"Parsing homepage: {response.url}")
        
        # This selector is a good starting point for Times of India
        for link in response.css('div.main-content a::attr(href)').getall():
            yield response.follow(link, self.parse_article)

    def parse_article(self, response):
        """
        Parses an individual article page to extract the title and body.
        This is a more robust version using multiple selectors.
        """
        logging.info(f"Parsing article page: {response.url}")
        
        # Use multiple selectors to find the title, as a fallback
        title_selectors = ['h1.ufTMv::text', 'h1.fYpUo::text', 'h1.jLz28::text', 'h1.undefined::text']
        title = 'No Title Found'
        for selector in title_selectors:
            found_title = response.css(selector).get()
            if found_title:
                title = found_title
                break
        
        # Use multiple selectors to find the article body content
        body_selectors = [
            'div.E8VGP p::text',  # For the first example
            'div._s30J p::text', # For the second example
            'div._s8Jk.wU-H2 p::text',
            'div.GgM6V p::text',
            'div.article_body p::text',
            'div.story-body p::text',
            'div#article-content p::text',
        ]
        
        body_parts = []
        for selector in body_selectors:
            body_parts.extend(response.css(selector).getall())
        
        body = ' '.join(body_parts).strip()
        
        # Clean the body to remove any unwanted text from ads or sign-up banners
        if "Subscribe Now" in body:
            body = body.split("Subscribe Now")[0].strip()
        if "TOI+ FAQs" in body:
            body = body.split("TOI+ FAQs")[0].strip()
        
        # Categorize the article based on its title and body
        if title != 'No Title Found' and body:
            full_text = f"{title} {body}"
            category = categorize_text(full_text)
            
            # Store the categorized article title in the class variable
            self.categorized_news[category].append(title.strip())

    def closed(self, reason):
        """
        This method is called when the spider finishes crawling.
        It saves the final results to a JSON file.
        """
        logging.info(f"Spider finished crawling. Reason: {reason}")
        save_to_json(dict(self.categorized_news))
        print(f"The categorized news has been saved to 'categorized_news.json'")

def main():
    """
    Main function to run the Scrapy spider.
    """
    process = CrawlerProcess()
    process.crawl(NewsSpider)
    process.start()

if __name__ == '__main__':
    main()

