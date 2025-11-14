# 🗜️ Sentiment-Driven Compression Hub v2.0

A comprehensive web application for text compression, sentiment analysis, topic modeling, and data visualization.

## ✨ Features

### 🎯 Core Features
- **Multi-Algorithm Compression**: Huffman, LZMA, and Zstandard compression
- **Sentiment Analysis**: VADER-based sentiment scoring with visualization
- **Topic Modeling**: LDA-based topic extraction and analysis
- **Interactive Visualizations**: Plotly-powered interactive charts
- **Batch Processing**: Process multiple files simultaneously
- **Decompression**: Decompress .xz and .zst files
- **PDF Export**: Generate professional analysis reports

### 📊 Analysis Capabilities
- Compression ratio comparison across algorithms
- Sentiment trends over time (with date column)
- Topic distribution and keyword extraction
- Word clouds and N-gram analysis
- Text summarization
- Comprehensive statistics

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone or download the repository**

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Download NLTK data** (automatic on first run):
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

## 💻 Usage

### Running the Web Application

```bash
streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`



## 📖 User Guide

### Single File Mode

1. **Upload a file** (.txt or .csv) or paste text directly
2. For CSV files:
   - Select the text column to analyze
   - Optionally select a date column for timeline analysis
3. Click **Analyze** to process
4. View results across multiple sections:
   - Compression performance
   - Sentiment analysis
   - Topic modeling
   - NLP insights
5. Download compressed files or export PDF report

### Batch Processing Mode

1. Upload multiple files (txt or csv)
2. Click **Process All Files**
3. View aggregated statistics and individual file results
4. Download batch results as CSV

### Decompression Mode

1. Upload a compressed file (.xz, .zst)
2. Click **Decompress File**
3. View and download decompressed content





## 📦 Project Structure

```
.
├── app.py                      # Main Streamlit application
├── api_server.py              # Flask REST API server
├── compression.py             # Compression algorithms
├── decompression.py           # Decompression utilities
├── sentiment.py               # Sentiment analysis
├── topic_modeling.py          # LDA topic extraction
├── features.py                # NLP features (wordcloud, n-grams, summary)
├── file_handler.py            # File upload handling
├── visualize_plotly.py        # Interactive Plotly visualizations
├── batch_processor.py         # Batch file processing
├── pdf_export.py              # PDF report generation
├── huffman.py                 # Huffman coding implementation
├── visualize.py               # Matplotlib visualizations (legacy)
├── requirements.txt           # Python dependencies
├── README.md                  # This file
└── CHANGELOG.md               # Version history
```

## 🛠️ Technologies Used

- **Frontend**: Streamlit
- **Visualization**: Plotly, Matplotlib, Seaborn
- **Compression**: LZMA, Zstandard, Huffman (custom)
- **NLP**: NLTK, VADER Sentiment, Sumy, scikit-learn
- **API**: Flask, Flask-CORS
- **PDF**: ReportLab
- **Data**: Pandas, NumPy

## 📊 Supported File Formats

### Input
- **Text files**: .txt
- **CSV files**: .csv (with automatic encoding detection)

### Output
- **Compressed**: .xz (LZMA), .zst (Zstandard), .huff (Huffman)
- **Reports**: .pdf
- **Data**: .csv

## ⚙️ Configuration

### File Size Limits
- Maximum upload: 200 MB
- Maximum compression: 50 MB
- Sentiment analysis: 100,000 characters

### Compression Settings
- LZMA preset: 3 (balanced)
- Zstandard level: 3 (balanced)
- Huffman: Custom implementation

### Topic Modeling
- Default topics: 5
- Range: 2-10 topics
- Algorithm: Latent Dirichlet Allocation (LDA)



## 📈 Performance Tips

1. **Large Files**: For files >50MB, expect longer processing times
2. **Batch Processing**: Process similar file types together for better performance
3. **CSV Files**: Select specific columns rather than processing entire dataset
4. **Caching**: Results are cached - re-running analysis on same data is instant
5. **API**: Use API for automated/programmatic access to avoid UI overhead

## 🐛 Troubleshooting

### Common Issues

**1. NLTK Data Not Found**
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

**2. API Not Starting**
```bash
# Check if port 5000 is available
# On Windows:
netstat -ano | findstr :5000

# On Linux/Mac:
lsof -i :5000
```

**3. Memory Issues with Large Files**
- Reduce file size
- Use batch processing with smaller chunks
- Increase system RAM allocation

**4. Encoding Errors**
- The app auto-detects encoding
- If issues persist, convert file to UTF-8 before upload

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Additional compression algorithms
- More NLP features
- Enhanced visualizations
- Performance optimizations
- Additional export formats

## 📝 License

This project is created for educational purposes.

## 👥 Team

Made with ❤️ by Team_18

## 🔄 Version History

### v2.0 (Current)
- ✅ Added decompression feature
- ✅ Implemented batch file processing
- ✅ Integrated interactive Plotly charts
- ✅ Added sentiment trends over time
- ✅ Implemented topic modeling (LDA)
- ✅ Added PDF report export
- ✅ Implemented dark mode
- ✅ Created REST API endpoints
- ✅ Enhanced error handling
- ✅ Added caching for performance
- ✅ Improved UI/UX

### v1.0
- Basic compression (Huffman, LZMA, Zstandard)
- Sentiment analysis
- Word clouds and n-grams
- CSV support

## 📞 Support

For issues or questions:
1. Check the troubleshooting section
2. Review the API documentation
3. Check CHANGELOG.md for known issues

## 🎯 Future Enhancements

Potential features for future versions:
- Cloud storage integration (S3, Google Drive)
- User authentication and history
- Real-time collaboration
- Custom compression dictionaries
- More machine learning models
- Webhook support
- Scheduled processing
- Docker containerization

---

**Happy Analyzing! 🚀**
