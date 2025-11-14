import matplotlib.pyplot as plt
from wordcloud import WordCloud
import pandas as pd
import nltk
from collections import Counter
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer

# Ensure NLTK punkt is available
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)


def generate_wordcloud(text):
    """Generate a word cloud visualization from text."""
    if not text or len(text.strip()) == 0:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.text(0.5, 0.5, 'No text available', ha='center', va='center')
        ax.axis('off')
        return fig
    
    try:
        wordcloud = WordCloud(
            width=800,
            height=400,
            background_color='white',
            colormap='viridis',
            max_words=100
        ).generate(text)
        
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        return fig
    except Exception as e:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.text(0.5, 0.5, f'Error generating wordcloud: {str(e)}', ha='center', va='center')
        ax.axis('off')
        return fig
    finally:
        plt.close('all')


def analyze_ngrams(text, n=2, top_k=10):
    """Analyze n-grams in text and return top k most common."""
    if not text or len(text.strip()) == 0:
        return pd.DataFrame({'N-gram': [], 'Frequency': []})
    
    try:
        tokens = nltk.word_tokenize(text.lower())
        tokens = [t for t in tokens if t.isalnum()]
        
        if len(tokens) < n:
            return pd.DataFrame({'N-gram': [], 'Frequency': []})
        
        ngrams = [' '.join(tokens[i:i+n]) for i in range(len(tokens)-n+1)]
        ngram_freq = Counter(ngrams).most_common(top_k)
        
        return pd.DataFrame(ngram_freq, columns=['N-gram', 'Frequency'])
    except Exception as e:
        return pd.DataFrame({'N-gram': [f'Error: {str(e)}'], 'Frequency': [0]})


def summarize_text(text, sentences_count=3):
    """Generate a summary of the text using LSA algorithm."""
    if not text or len(text.strip()) == 0:
        return "No text available to summarize."
    
    # Limit text length for performance
    max_chars = 50000
    if len(text) > max_chars:
        text = text[:max_chars] + "..."
    
    try:
        parser = PlaintextParser.from_string(text, Tokenizer("english"))
        summarizer = LsaSummarizer()
        summary = summarizer(parser.document, sentences_count)
        
        summary_text = " ".join([str(sentence) for sentence in summary])
        return summary_text if summary_text else "Unable to generate summary."
    except Exception as e:
        return f"Error generating summary: {str(e)}"
