import pandas as pd
from compression import compress_all
from sentiment import analyze_sentiment
import time
from datetime import datetime


def process_single_file(file_name, file_content, file_type):
    """
    Process a single file for compression and sentiment analysis.
    
    Returns:
        dict: Results for this file
    """
    result = {
        'file_name': file_name,
        'file_type': file_type,
        'processed_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'status': 'success',
        'error': None
    }
    
    try:
        # Get text content
        if file_type == 'csv':
            # For CSV, we'll just get a sample for batch processing
            text_content = file_content[:10000]  # First 10K chars
        else:
            text_content = file_content
        
        # Compression
        start_time = time.time()
        compression_results = compress_all(text_content)
        compression_time = time.time() - start_time
        
        # Get best compression
        best_compression = max(compression_results, key=lambda x: x['Compression Ratio'])
        
        result['original_size'] = best_compression['Original Size']
        result['best_algorithm'] = best_compression['Algorithm']
        result['best_ratio'] = best_compression['Compression Ratio']
        result['compressed_size'] = best_compression['Compressed Size']
        result['compression_time'] = compression_time
        
        # Sentiment analysis
        start_time = time.time()
        sentiment, overall, _ = analyze_sentiment(text_content)
        sentiment_time = time.time() - start_time
        
        result['sentiment_compound'] = sentiment['compound']
        result['sentiment_overall'] = overall
        result['sentiment_positive'] = sentiment['pos']
        result['sentiment_neutral'] = sentiment['neu']
        result['sentiment_negative'] = sentiment['neg']
        result['sentiment_time'] = sentiment_time
        
    except Exception as e:
        result['status'] = 'failed'
        result['error'] = str(e)
    
    return result


def process_batch(files_data):
    """
    Process multiple files in batch.
    
    Args:
        files_data: List of tuples (file_name, file_content, file_type)
        
    Returns:
        pd.DataFrame: Results for all files
    """
    results = []
    
    for file_name, file_content, file_type in files_data:
        result = process_single_file(file_name, file_content, file_type)
        results.append(result)
    
    return pd.DataFrame(results)


def generate_batch_summary(results_df):
    """
    Generate summary statistics for batch processing.
    
    Returns:
        dict: Summary statistics
    """
    successful = results_df[results_df['status'] == 'success']
    
    if len(successful) == 0:
        return {
            'total_files': len(results_df),
            'successful': 0,
            'failed': len(results_df),
            'error': 'All files failed to process'
        }
    
    summary = {
        'total_files': len(results_df),
        'successful': len(successful),
        'failed': len(results_df) - len(successful),
        'total_original_size': successful['original_size'].sum(),
        'total_compressed_size': successful['compressed_size'].sum(),
        'average_compression_ratio': successful['best_ratio'].mean(),
        'total_space_saved': successful['original_size'].sum() - successful['compressed_size'].sum(),
        'average_sentiment': successful['sentiment_compound'].mean(),
        'positive_files': len(successful[successful['sentiment_overall'] == 'Positive']),
        'neutral_files': len(successful[successful['sentiment_overall'] == 'Neutral']),
        'negative_files': len(successful[successful['sentiment_overall'] == 'Negative']),
        'total_processing_time': successful['compression_time'].sum() + successful['sentiment_time'].sum()
    }
    
    return summary
