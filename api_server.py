from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import io
import json
from compression import compress_all
from sentiment import analyze_sentiment
from decompression import decompress_file
from topic_modeling import extract_topics
import pandas as pd

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# API Configuration
API_VERSION = "v1"
MAX_TEXT_SIZE = 10 * 1024 * 1024  # 10 MB for API


@app.route('/', methods=['GET'])
def home():
    """API home endpoint with documentation."""
    return jsonify({
        'name': 'Sentiment-Driven Compression Hub API',
        'version': API_VERSION,
        'endpoints': {
            '/api/compress': 'POST - Compress text',
            '/api/decompress': 'POST - Decompress file',
            '/api/sentiment': 'POST - Analyze sentiment',
            '/api/topics': 'POST - Extract topics',
            '/api/analyze': 'POST - Full analysis (compression + sentiment + topics)',
            '/api/health': 'GET - Health check'
        },
        'documentation': 'Send POST requests with JSON body containing "text" field'
    })


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'version': API_VERSION
    })


@app.route('/api/compress', methods=['POST'])
def api_compress():
    """
    Compress text using multiple algorithms.
    
    Request body:
        {
            "text": "text to compress"
        }
    """
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({'error': 'Missing "text" field in request body'}), 400
        
        text = data['text']
        
        if len(text) > MAX_TEXT_SIZE:
            return jsonify({'error': f'Text too large. Maximum size is {MAX_TEXT_SIZE} bytes'}), 400
        
        # Compress
        results = compress_all(text)
        
        # Remove binary data for JSON response
        for result in results:
            result['Data'] = f"{len(result['Data'])} bytes"
        
        return jsonify({
            'success': True,
            'results': results
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/decompress', methods=['POST'])
def api_decompress():
    """
    Decompress file.
    
    Request: multipart/form-data with 'file' field
    """
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        file_bytes = file.read()
        
        # Decompress
        text, comp_type, success, error = decompress_file(file_bytes)
        
        if not success:
            return jsonify({
                'success': False,
                'error': error,
                'compression_type': comp_type
            }), 400
        
        return jsonify({
            'success': True,
            'text': text,
            'compression_type': comp_type,
            'decompressed_size': len(text)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/sentiment', methods=['POST'])
def api_sentiment():
    """
    Analyze sentiment of text.
    
    Request body:
        {
            "text": "text to analyze"
        }
    """
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({'error': 'Missing "text" field in request body'}), 400
        
        text = data['text']
        
        # Analyze sentiment
        sentiment, overall, _ = analyze_sentiment(text)
        
        return jsonify({
            'success': True,
            'sentiment': {
                'overall': overall,
                'compound': sentiment['compound'],
                'positive': sentiment['pos'],
                'neutral': sentiment['neu'],
                'negative': sentiment['neg']
            }
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/topics', methods=['POST'])
def api_topics():
    """
    Extract topics from text.
    
    Request body:
        {
            "text": "text to analyze",
            "n_topics": 5  (optional)
        }
    """
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({'error': 'Missing "text" field in request body'}), 400
        
        text = data['text']
        n_topics = data.get('n_topics', 5)
        
        # Extract topics
        topics_df, doc_topics_df, model_info = extract_topics(text, n_topics=n_topics)
        
        if 'error' in model_info:
            return jsonify({
                'success': False,
                'error': model_info['error']
            }), 400
        
        return jsonify({
            'success': True,
            'topics': topics_df.to_dict('records'),
            'model_info': model_info
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/analyze', methods=['POST'])
def api_full_analysis():
    """
    Perform full analysis: compression + sentiment + topics.
    
    Request body:
        {
            "text": "text to analyze",
            "include_compression": true,
            "include_sentiment": true,
            "include_topics": true,
            "n_topics": 5
        }
    """
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({'error': 'Missing "text" field in request body'}), 400
        
        text = data['text']
        include_compression = data.get('include_compression', True)
        include_sentiment = data.get('include_sentiment', True)
        include_topics = data.get('include_topics', True)
        n_topics = data.get('n_topics', 5)
        
        response = {'success': True}
        
        # Compression
        if include_compression:
            results = compress_all(text)
            for result in results:
                result['Data'] = f"{len(result['Data'])} bytes"
            response['compression'] = results
        
        # Sentiment
        if include_sentiment:
            sentiment, overall, _ = analyze_sentiment(text)
            response['sentiment'] = {
                'overall': overall,
                'compound': sentiment['compound'],
                'positive': sentiment['pos'],
                'neutral': sentiment['neu'],
                'negative': sentiment['neg']
            }
        
        # Topics
        if include_topics:
            topics_df, _, model_info = extract_topics(text, n_topics=n_topics)
            if 'error' not in model_info:
                response['topics'] = topics_df.to_dict('records')
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


def run_api_server(host='0.0.0.0', port=5000, debug=False):
    """Run the Flask API server."""
    app.run(host=host, port=port, debug=debug)


if __name__ == '__main__':
    print("Starting Sentiment-Driven Compression Hub API...")
    print("API Documentation available at http://localhost:5000/")
    run_api_server(debug=True)
