import streamlit as st
import pandas as pd
import nltk
import matplotlib.pyplot as plt
import plotly.graph_objects as go

# Import internal modules
from compression import compress_all
from sentiment import analyze_sentiment
from visualize_plotly import (
    create_compression_charts_plotly,
    create_sentiment_distribution_plotly,
    create_sentiment_timeline_plotly,
    create_topic_distribution_plotly,
    create_batch_summary_plotly
)
from features import generate_wordcloud, analyze_ngrams, summarize_text
from file_handler import read_uploaded_file
from decompression import decompress_file, get_compression_info
from topic_modeling import extract_topics, get_topic_distribution
from batch_processor import process_batch, generate_batch_summary
from pdf_export import create_pdf_report

# ----------------------------------------
# Streamlit Configuration
# ----------------------------------------
st.set_page_config(
    layout="wide",
    page_title="Sentiment-Driven Compression Hub",
    page_icon="🗜️"
)

# ----------------------------------------
# Theme Configuration
# ----------------------------------------
primary_color = "#667eea"
bg_color = "#ffffff"
text_color = "#000000"
card_bg = "#f8f9fa"

# ----------------------------------------
# Custom CSS Styling
# ----------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    * { font-family: 'Inter', sans-serif; }

    h1 {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 3rem !important;
        margin-bottom: 2rem;
    }

    h2, h3 { color: #667eea; font-weight: 600; }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f8f9fa 0%, #e9ecef 100%);
        padding: 2rem 1rem;
    }

    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
        width: 100%;
        box-shadow: 0 4px 15px rgba(102,126,234,0.3);
    }

    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102,126,234,0.4);
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------
# Ensure NLTK Resources
# ----------------------------------------
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)

# ----------------------------------------
# Session State Initialization
# ----------------------------------------
def init_session_state():
    defaults = {
        "text_to_compress": "",
        "df_stream": None,
        "df": None,
        "file_type": None,
        "column_to_compress": None,
        "analysis_done": False,
        "file_size_mb": 0,
        "mode": "single",  # single, batch, decompress
        "batch_files": [],
        "date_column": None
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_session_state()

# ----------------------------------------
# Helper Functions
# ----------------------------------------
@st.cache_data(show_spinner=False)
def cached_compression(text):
    """Cache compression results to avoid recomputation."""
    return compress_all(text)

@st.cache_data(show_spinner=False)
def cached_sentiment_analysis(text, is_csv, df_json, column):
    """Cache sentiment analysis results."""
    if is_csv and df_json is not None:
        df = pd.read_json(df_json)
        return analyze_sentiment(text, is_csv, df, column)
    return analyze_sentiment(text)

@st.cache_data(show_spinner=False)
def cached_topic_extraction(text, n_topics):
    """Cache topic modeling results."""
    return extract_topics(text, n_topics=n_topics)

def clear_session():
    """Clear all session state."""
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    init_session_state()

# ----------------------------------------
# Main Application
# ----------------------------------------
def main():
    # Header
    st.markdown("""
        <h1 style='text-align: center;'>🗜️ Sentiment-Driven Compression Hub</h1>
        <p style='text-align: center; color: #6c757d; font-size: 1.1rem;'>
            Compress, Analyze, and Visualize Your Data with Style
        </p>
    """, unsafe_allow_html=True)

    # Mode Selection
    st.markdown("### 📋 Select Mode")
    mode_tabs = st.tabs(["📄 Single File", "📦 Batch Processing", "📂 Decompress"])
    
    with mode_tabs[0]:
        handle_single_file_mode()
    
    with mode_tabs[1]:
        handle_batch_mode()
    
    with mode_tabs[2]:
        handle_decompress_mode()

    # Footer
    st.markdown("---")
    st.markdown("""
        <div style='text-align:center; color:#6c757d; padding:1rem;'>
            <p>Made by Team_18 | Sentiment-Driven Compression Hub v2.0</p>
        </div>
    """, unsafe_allow_html=True)

def handle_single_file_mode():
    """Handle single file analysis mode."""
    with st.sidebar:
        st.markdown("### 📤 Upload File")
        st.caption("Supported: .txt, .csv (Max 200 MB)")
        uploaded_file = st.file_uploader("Choose a file", type=["txt", "csv"], label_visibility="collapsed")
        
        if uploaded_file:
            file_size_bytes = uploaded_file.size
            # Display in KB if less than 1 MB, otherwise in MB
            if file_size_bytes < 1024 * 1024:
                file_size_kb = file_size_bytes / 1024
                st.info(f"📁 {uploaded_file.name} ({file_size_kb:.2f} KB)")
            else:
                file_size_mb = file_size_bytes / (1024 * 1024)
                st.info(f"📁 {uploaded_file.name} ({file_size_mb:.2f} MB)")
            
            if file_size_bytes / (1024 * 1024) > 50:
                st.warning("⚠️ Large file detected. Processing may take time.")
        
        analyze_file_button = st.button("🚀 Analyze File", width="stretch")

        st.markdown("---")
        st.markdown("### ✍️ Or Enter Text")
        manual_text = st.text_area("Enter text", height=150, placeholder="Type or paste your text here...", label_visibility="collapsed")
        analyze_manual_button = st.button("🚀 Analyze Text", width="stretch")

        st.markdown("---")
        if st.button("🧹 Clear Session", width="stretch"):
            clear_session()
            st.rerun()

    # File-based Analysis
    if analyze_file_button and uploaded_file is not None:
        clear_session()
        try:
            with st.spinner("Loading file..."):
                data, file_type = read_uploaded_file(uploaded_file)
                st.session_state.file_type = file_type
                st.session_state.file_size_mb = uploaded_file.size / (1024 * 1024)

                if file_type == "csv_stream":
                    st.session_state.df_stream = data
                    st.session_state.df = next(data)
                    st.session_state.analysis_done = False
                else:
                    st.session_state.text_to_compress = data
                    st.session_state.analysis_done = True
                    
                st.success("✅ File loaded successfully!")

        except Exception as e:
            st.error(f"❌ Error: {e}")

    # Manual Text Entry
    if analyze_manual_button:
        if not manual_text or len(manual_text.strip()) == 0:
            st.error("❌ Please enter some text to analyze.")
        else:
            clear_session()
            st.session_state.df = None
            st.session_state.text_to_compress = manual_text
            st.session_state.analysis_done = True
            st.success("✅ Text loaded successfully!")

    # CSV Handling
    if st.session_state.df is not None and not st.session_state.df.empty:
        with st.expander("📄 CSV Preview", expanded=True):
            st.dataframe(st.session_state.df.head(100), width="stretch")
            st.caption(f"Showing first 100 rows of {len(st.session_state.df)} total rows")

        text_columns = st.session_state.df.select_dtypes(include=["object"]).columns
        if len(text_columns) == 0:
            st.warning("⚠️ No text columns found in CSV.")
        else:
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown("### 🎯 Select Column for Analysis")
                st.session_state.column_to_compress = st.selectbox(
                    "Choose a column", 
                    text_columns, 
                    label_visibility="collapsed"
                )
            
            with col2:
                st.markdown("### 📅 Date Column (Optional)")
                all_columns = list(st.session_state.df.columns)
                date_options = ["None"] + all_columns
                selected_date = st.selectbox("For timeline", date_options, label_visibility="collapsed")
                st.session_state.date_column = None if selected_date == "None" else selected_date

            if st.button("📊 Analyze Column", width="content"):
                with st.spinner("Processing CSV data..."):
                    try:
                        all_chunks = [st.session_state.df]
                        if st.session_state.df_stream:
                            with st.spinner("Loading remaining data..."):
                                all_chunks.extend(list(st.session_state.df_stream))

                        full_df = pd.concat(all_chunks, ignore_index=True)
                        st.session_state.df = full_df
                        st.session_state.text_to_compress = " ".join(
                            full_df[st.session_state.column_to_compress].dropna().astype(str)
                        )
                        st.session_state.analysis_done = True
                        st.success(f"✅ Processed {len(full_df)} rows successfully!")
                    except Exception as e:
                        st.error(f"❌ Error processing CSV: {e}")

    # Analysis Execution
    if st.session_state.analysis_done and st.session_state.text_to_compress:
        display_analysis_results()

def display_analysis_results():
    """Display comprehensive analysis results."""
    # Quick stats for text files
    if st.session_state.df is None or st.session_state.df.empty:
        with st.expander("📄 Text Overview", expanded=True):
            text = st.session_state.text_to_compress
            word_count = len(text.split())
            char_count = len(text)
            line_count = len(text.splitlines()) if text.strip() else 0
            
            col1, col2, col3 = st.columns(3)
            col1.metric("📝 Words", f"{word_count:,}")
            col2.metric("🔤 Characters", f"{char_count:,}")
            col3.metric("📏 Lines", f"{line_count:,}")
            
            st.text_area("File Content", text[:5000] + ("..." if len(text) > 5000 else ""), height=300, disabled=True)
            if len(text) > 5000:
                st.caption("Showing first 5000 characters")

    # Compression Section with Plotly
    st.markdown("## 📊 Compression Performance Analysis")

    try:
        with st.spinner("Analyzing compression algorithms..."):
            results = cached_compression(st.session_state.text_to_compress)
            df_results = pd.DataFrame(results)

        with st.expander("📈 Compression Results", expanded=True):
            display_df = df_results.drop(columns=["Data"]).copy()
            
            if "Error" in display_df.columns:
                display_df = display_df.drop(columns=["Error"])
            
            st.dataframe(
                display_df.style.background_gradient(
                    subset=["Compression Ratio"], cmap="RdYlGn"
                ).format({
                    "Compression Ratio": "{:.2f}%",
                    "Compression Time (s)": "{:.4f}",
                    "Original Size": "{:,}",
                    "Compressed Size": "{:,}"
                }), 
                width="stretch"
            )

            valid_results = df_results[df_results["Compression Ratio"] > 0]
            if not valid_results.empty:
                best = valid_results.loc[valid_results["Compression Ratio"].idxmax()]
                st.success(f"🏆 **{best['Algorithm']}** achieved highest compression ({best['Compression Ratio']:.2f}%).")
                
                # Interactive Plotly Chart
                fig = create_compression_charts_plotly(valid_results)
                st.plotly_chart(fig, width="stretch")

                # Download buttons for all algorithms
                st.markdown("### 📥 Download Compressed Files")
                cols = st.columns(len(valid_results))
                for idx, (_, row) in enumerate(valid_results.iterrows()):
                    with cols[idx]:
                        st.download_button(
                            label=f"{row['Algorithm']}\n({row['Compression Ratio']:.1f}%)",
                            data=row["Data"],
                            file_name=row["File"],
                            width="stretch",
                            key=f"download_{row['Algorithm']}"
                        )
            else:
                st.error("❌ All compression algorithms failed.")

    except Exception as e:
        st.error(f"❌ Compression error: {e}")

    # Sentiment Analysis with Timeline
    st.markdown("## 🔬 Sentiment Analysis")
    
    try:
        with st.expander("🎭 Sentiment Insights", expanded=True):
            if st.session_state.df is not None and st.session_state.column_to_compress is not None:
                with st.spinner("Analyzing sentiment..."):
                    df_json = st.session_state.df.to_json()
                    sentiment_df, avg_sent, overall = cached_sentiment_analysis(
                        st.session_state.text_to_compress, 
                        True, 
                        df_json, 
                        st.session_state.column_to_compress
                    )

                col1, col2 = st.columns(2)
                with col1:
                    st.metric("📊 Average Sentiment", f"{avg_sent:.4f}")
                with col2:
                    sentiment_color = "🟢" if overall == "Positive" else ("🔴" if overall == "Negative" else "🟡")
                    st.metric("🎯 Overall", f"{sentiment_color} {overall}")

                st.dataframe(sentiment_df.head(100), width="stretch")
                if len(sentiment_df) > 100:
                    st.caption(f"Showing first 100 rows of {len(sentiment_df)} total rows")

                # Interactive Plotly Visualizations
                fig = create_sentiment_distribution_plotly(sentiment_df)
                st.plotly_chart(fig, width="stretch")

                # Sentiment Timeline (NEW FEATURE)
                if st.session_state.date_column:
                    st.markdown("### 📈 Sentiment Trend Over Time")
                    fig_timeline = create_sentiment_timeline_plotly(sentiment_df, st.session_state.date_column)
                    st.plotly_chart(fig_timeline, width="stretch")

                # Download sentiment results
                csv = sentiment_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Sentiment Analysis (CSV)",
                    data=csv,
                    file_name="sentiment_analysis.csv",
                    mime="text/csv",
                    width="stretch"
                )

            else:
                with st.spinner("Analyzing sentiment..."):
                    sentiment, overall, _ = cached_sentiment_analysis(
                        st.session_state.text_to_compress, 
                        False, 
                        None, 
                        None
                    )
                
                sentiment_color = "🟢" if overall == "Positive" else ("🔴" if overall == "Negative" else "🟡")
                st.metric("🎯 Overall Sentiment", f"{sentiment_color} {overall}")
                
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Positive", f"{sentiment['pos']:.3f}")
                col2.metric("Neutral", f"{sentiment['neu']:.3f}")
                col3.metric("Negative", f"{sentiment['neg']:.3f}")
                col4.metric("Compound", f"{sentiment['compound']:.3f}")

    except Exception as e:
        st.error(f"❌ Sentiment analysis error: {e}")

    # Topic Modeling (NEW FEATURE)
    st.markdown("## 🎯 Topic Modeling")
    
    try:
        with st.expander("🔍 Discovered Topics", expanded=True):
            n_topics = st.slider("Number of topics to extract", 2, 10, 5)
            
            with st.spinner("Extracting topics..."):
                topics_df, doc_topics_df, model_info = cached_topic_extraction(
                    st.session_state.text_to_compress, 
                    n_topics
                )
            
            if not topics_df.empty and 'error' not in model_info:
                st.dataframe(topics_df[['Topic', 'Top Words']], width="stretch")
                
                # Interactive topic visualization
                fig_topics = create_topic_distribution_plotly(topics_df)
                if fig_topics:
                    st.plotly_chart(fig_topics, width="stretch")
                
                st.caption(f"Model Perplexity: {model_info.get('perplexity', 'N/A'):.2f}")
            else:
                st.warning("⚠️ Unable to extract topics. Text may be too short or uniform.")

    except Exception as e:
        st.error(f"❌ Topic modeling error: {e}")

    # NLP Visual Insights
    st.markdown("## 🧠 Text-Based Insights")
    
    try:
        with st.expander("🔍 NLP Visualization", expanded=True):
            tab1, tab2, tab3 = st.tabs(["☁️ Word Cloud", "📊 N-grams", "📝 Summary"])
            
            with tab1:
                with st.spinner("Generating word cloud..."):
                    fig = generate_wordcloud(st.session_state.text_to_compress)
                    st.pyplot(fig, width="stretch")
                    plt.close(fig)
            
            with tab2:
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Top 10 Bigrams**")
                    with st.spinner("Analyzing bigrams..."):
                        bigrams_df = analyze_ngrams(st.session_state.text_to_compress, 2)
                        st.dataframe(bigrams_df, width="stretch")
                with col2:
                    st.markdown("**Top 10 Trigrams**")
                    with st.spinner("Analyzing trigrams..."):
                        trigrams_df = analyze_ngrams(st.session_state.text_to_compress, 3)
                        st.dataframe(trigrams_df, width="stretch")
            
            with tab3:
                with st.spinner("Generating summary..."):
                    summary = summarize_text(st.session_state.text_to_compress)
                    st.info(summary)

    except Exception as e:
        st.error(f"❌ NLP analysis error: {e}")

    # Export PDF Report (NEW FEATURE)
    st.markdown("## 📄 Export Report")
    if st.button("📥 Generate PDF Report", width="content"):
        with st.spinner("Generating PDF report..."):
            try:
                # Prepare data for PDF
                report_data = {
                    'file_name': 'Analysis Report',
                    'analysis_type': 'Compression & Sentiment & Topics',
                    'summary': f"Comprehensive analysis completed on {len(st.session_state.text_to_compress)} characters of text.",
                    'compression_results': df_results.drop(columns=['Data']) if 'df_results' in locals() else None,
                    'sentiment_results': {
                        'overall': overall if 'overall' in locals() else 'N/A',
                        'compound': sentiment['compound'] if 'sentiment' in locals() else 0,
                        'pos': sentiment['pos'] if 'sentiment' in locals() else 0,
                        'neu': sentiment['neu'] if 'sentiment' in locals() else 0,
                        'neg': sentiment['neg'] if 'sentiment' in locals() else 0
                    },
                    'topics': topics_df if 'topics_df' in locals() and not topics_df.empty else pd.DataFrame(),
                    'statistics': {
                        'word_count': len(st.session_state.text_to_compress.split()),
                        'char_count': len(st.session_state.text_to_compress),
                        'line_count': len(st.session_state.text_to_compress.splitlines()),
                        'avg_word_length': sum(len(word) for word in st.session_state.text_to_compress.split()) / len(st.session_state.text_to_compress.split()) if st.session_state.text_to_compress.split() else 0
                    }
                }
                
                pdf_bytes = create_pdf_report(report_data)
                
                st.download_button(
                    label="📥 Download PDF Report",
                    data=pdf_bytes,
                    file_name=f"analysis_report_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                    mime="application/pdf",
                    width="content"
                )
                st.success("✅ PDF report generated successfully!")
            except Exception as e:
                st.error(f"❌ PDF generation error: {e}")

def handle_batch_mode():
    """Handle batch file processing mode."""
    st.markdown("### 📦 Batch File Processing")
    st.caption("Upload multiple files for simultaneous analysis")
    
    uploaded_files = st.file_uploader(
        "Choose multiple files", 
        type=["txt", "csv"], 
        accept_multiple_files=True,
        key="batch_uploader"
    )
    
    if uploaded_files:
        st.info(f"📁 {len(uploaded_files)} files selected")
        
        if st.button("🚀 Process All Files", width="content"):
            with st.spinner(f"Processing {len(uploaded_files)} files..."):
                try:
                    # Prepare files data
                    files_data = []
                    for uploaded_file in uploaded_files:
                        try:
                            data, file_type = read_uploaded_file(uploaded_file)
                            if file_type == "csv_stream":
                                # For CSV, get first chunk
                                data = next(data)
                                text_content = " ".join(data.iloc[:, 0].dropna().astype(str))
                            else:
                                text_content = data
                            
                            files_data.append((uploaded_file.name, text_content, file_type))
                        except Exception as e:
                            st.warning(f"⚠️ Skipped {uploaded_file.name}: {e}")
                    
                    # Process batch
                    results_df = process_batch(files_data)
                    summary = generate_batch_summary(results_df)
                    
                    # Display results
                    st.success(f"✅ Processed {summary['successful']} of {summary['total_files']} files successfully!")
                    
                    # Summary metrics
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Total Files", summary['total_files'])
                    col2.metric("Successful", summary['successful'])
                    col3.metric("Avg Compression", f"{summary['average_compression_ratio']:.2f}%")
                    col4.metric("Space Saved", f"{summary['total_space_saved'] / 1024:.2f} KB")
                    
                    # Detailed results table
                    st.markdown("### 📊 Detailed Results")
                    st.dataframe(results_df, width="stretch")
                    
                    # Interactive visualization
                    fig_batch = create_batch_summary_plotly(results_df)
                    if fig_batch:
                        st.plotly_chart(fig_batch, width="stretch")
                    
                    # Download results
                    csv = results_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Download Batch Results (CSV)",
                        data=csv,
                        file_name=f"batch_results_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
                    
                except Exception as e:
                    st.error(f"❌ Batch processing error: {e}")
    else:
        st.info("👆 Upload multiple files to get started with batch processing")


def handle_decompress_mode():
    """Handle file decompression mode."""
    st.markdown("### 📂 Decompress Files")
    st.caption("Upload compressed files (.xz, .zst) to decompress")
    
    compressed_file = st.file_uploader(
        "Choose a compressed file", 
        type=["xz", "zst", "huff"],
        key="decompress_uploader"
    )
    
    if compressed_file:
        file_bytes = compressed_file.read()
        
        # Show file info
        info = get_compression_info(file_bytes)
        st.info(f"📁 {compressed_file.name} ({info['compressed_size_mb']:.2f} MB)")
        st.caption(f"Detected format: {info['type'].upper()}")
        
        if st.button("🔓 Decompress File", width="content"):
            with st.spinner("Decompressing..."):
                try:
                    text, comp_type, success, error = decompress_file(file_bytes)
                    
                    if success:
                        st.success(f"✅ Successfully decompressed using {comp_type}!")
                        
                        # Display decompressed content
                        with st.expander("📄 Decompressed Content", expanded=True):
                            word_count = len(text.split())
                            char_count = len(text)
                            
                            col1, col2, col3 = st.columns(3)
                            col1.metric("📝 Words", f"{word_count:,}")
                            col2.metric("🔤 Characters", f"{char_count:,}")
                            col3.metric("📏 Decompression Ratio", f"{len(file_bytes) / len(text.encode()):.2%}")
                            
                            st.text_area("Content", text[:5000] + ("..." if len(text) > 5000 else ""), height=400, disabled=True)
                            if len(text) > 5000:
                                st.caption("Showing first 5000 characters")
                        
                        # Download decompressed file
                        st.download_button(
                            label="📥 Download Decompressed File",
                            data=text.encode('utf-8'),
                            file_name=f"decompressed_{compressed_file.name.rsplit('.', 1)[0]}.txt",
                            mime="text/plain"
                        )
                    else:
                        st.error(f"❌ Decompression failed: {error}")
                        
                except Exception as e:
                    st.error(f"❌ Error: {e}")
    else:
        st.info("👆 Upload a compressed file to decompress it")





# ----------------------------------------
# Run Application
# ----------------------------------------
if __name__ == "__main__":
    main()
