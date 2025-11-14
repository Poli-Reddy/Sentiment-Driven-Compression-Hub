from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import pandas as pd
from functools import lru_cache

# Constants
POSITIVE_THRESHOLD = 0.05
NEGATIVE_THRESHOLD = -0.05
MAX_TEXT_LENGTH = 100000  # Increased from 10000

analyzer = SentimentIntensityAnalyzer()

@lru_cache(maxsize=1024)
def cached_polarity(text):
    """Cache sentiment analysis results for faster repeated access."""
    return analyzer.polarity_scores(text)

def analyze_sentiment(text, is_csv=False, df=None, column_to_compress=None):
    """
    Perform sentiment analysis for text or CSV column.
    Returns:
      - If CSV: DataFrame with all rows and sentiment scores.
      - If text: Single sentiment dictionary and label.
    """

    if is_csv and df is not None and column_to_compress is not None:
        # Ensure all entries are strings and drop NaNs
        data_series = df[column_to_compress].dropna().astype(str)

        # 🔹 Compute sentiment for all rows (no sample limit)
        sentiments = data_series.apply(cached_polarity)
        sentiment_df = pd.DataFrame(sentiments.tolist(), index=data_series.index)

        # Add overall sentiment label for each row
        sentiment_df['Overall'] = sentiment_df['compound'].apply(
            lambda c: 'Positive' if c >= POSITIVE_THRESHOLD else ('Negative' if c <= NEGATIVE_THRESHOLD else 'Neutral')
        )

        # 🔹 Merge with original DataFrame
        merged_df = df.copy()
        merged_df = merged_df.join(sentiment_df, how="left")

        # Compute global averages
        avg_sentiment = sentiment_df['compound'].mean()
        overall_sentiment = (
            'Positive' if avg_sentiment >= POSITIVE_THRESHOLD else
            ('Negative' if avg_sentiment <= NEGATIVE_THRESHOLD else 'Neutral')
        )

        return merged_df, avg_sentiment, overall_sentiment

    else:
        # For plain text input (non-CSV)
        text_sample = text[:MAX_TEXT_LENGTH]
        sentiment = cached_polarity(text_sample)
        overall_sentiment = (
            'Positive' if sentiment['compound'] >= POSITIVE_THRESHOLD else
            ('Negative' if sentiment['compound'] <= NEGATIVE_THRESHOLD else 'Neutral')
        )
        return sentiment, overall_sentiment, None
