from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords

# Ensure stopwords are available
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)


def extract_topics(text, n_topics=5, n_words=10, max_features=1000):
    """
    Extract topics from text using LDA (Latent Dirichlet Allocation).
    
    Args:
        text: Input text or list of documents
        n_topics: Number of topics to extract
        n_words: Number of top words per topic
        max_features: Maximum number of features for vectorization
        
    Returns:
        tuple: (topics_df, document_topics_df, model_info)
    """
    try:
        # Prepare text
        if isinstance(text, str):
            # Split into sentences as documents
            documents = [s.strip() for s in text.split('.') if len(s.strip()) > 20]
        else:
            documents = text
        
        if len(documents) < n_topics:
            n_topics = max(2, len(documents) // 2)
        
        # Vectorization
        stop_words = list(stopwords.words('english'))
        vectorizer = CountVectorizer(
            max_features=max_features,
            stop_words=stop_words,
            min_df=2,
            max_df=0.8,
            ngram_range=(1, 2)
        )
        
        doc_term_matrix = vectorizer.fit_transform(documents)
        
        # LDA Model
        lda_model = LatentDirichletAllocation(
            n_components=n_topics,
            random_state=42,
            max_iter=20,
            learning_method='online'
        )
        
        lda_output = lda_model.fit_transform(doc_term_matrix)
        
        # Extract topics
        feature_names = vectorizer.get_feature_names_out()
        topics_data = []
        
        for topic_idx, topic in enumerate(lda_model.components_):
            top_indices = topic.argsort()[-n_words:][::-1]
            top_words = [feature_names[i] for i in top_indices]
            top_weights = [topic[i] for i in top_indices]
            
            topics_data.append({
                'Topic': f'Topic {topic_idx + 1}',
                'Top Words': ', '.join(top_words[:5]),
                'All Words': ', '.join(top_words),
                'Weights': top_weights
            })
        
        topics_df = pd.DataFrame(topics_data)
        
        # Document-topic distribution
        doc_topics = []
        for doc_idx, doc_dist in enumerate(lda_output):
            dominant_topic = doc_dist.argmax()
            doc_topics.append({
                'Document': f'Doc {doc_idx + 1}',
                'Dominant Topic': f'Topic {dominant_topic + 1}',
                'Topic Probability': doc_dist[dominant_topic],
                'Distribution': doc_dist
            })
        
        doc_topics_df = pd.DataFrame(doc_topics)
        
        # Model info
        model_info = {
            'n_topics': n_topics,
            'n_documents': len(documents),
            'perplexity': lda_model.perplexity(doc_term_matrix),
            'log_likelihood': lda_model.score(doc_term_matrix)
        }
        
        return topics_df, doc_topics_df, model_info
        
    except Exception as e:
        # Return empty results on error
        return pd.DataFrame(), pd.DataFrame(), {'error': str(e)}


def get_topic_distribution(text, n_topics=5):
    """
    Get simplified topic distribution for visualization.
    
    Returns:
        pd.DataFrame: Topic distribution
    """
    topics_df, _, model_info = extract_topics(text, n_topics=n_topics)
    
    if topics_df.empty:
        return pd.DataFrame({'Topic': ['No topics found'], 'Relevance': [0]})
    
    # Simplified for display
    result = pd.DataFrame({
        'Topic': topics_df['Topic'],
        'Keywords': topics_df['Top Words'],
        'Relevance': [f"{i*10}%" for i in range(len(topics_df), 0, -1)]
    })
    
    return result
