import matplotlib.pyplot as plt


def create_comparison_chart(df_results):
    """Create comparison charts for compression algorithms."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    algorithms = df_results['Algorithm']
    compression_ratios = df_results['Compression Ratio']
    compression_times = df_results['Compression Time (s)']

    colors = ['#4CAF50', '#2196F3', '#FFC107']

    ax[0].bar(algorithms, compression_ratios, color=colors)
    ax[0].set_ylabel("Compression Ratio (%)")
    ax[0].set_title("Compression Ratio Comparison")
    ax[0].grid(axis='y', linestyle='--', alpha=0.5)

    ax[1].bar(algorithms, compression_times, color=colors)
    ax[1].set_ylabel("Compression Time (s)")
    ax[1].set_title("Compression Time Comparison")
    ax[1].grid(axis='y', linestyle='--', alpha=0.5)

    plt.tight_layout()
    return fig


def create_sentiment_visualizations(sentiment_df):
    """Create sentiment analysis visualizations."""
    import seaborn as sns
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Sentiment Category Distribution
    sns.countplot(x='Overall', data=sentiment_df, palette='coolwarm', ax=ax1)
    ax1.set_title("Sentiment Distribution")
    ax1.set_xlabel("Sentiment")
    ax1.set_ylabel("Count")
    
    # Compound Score Histogram
    sns.histplot(sentiment_df['compound'], bins=20, kde=True, ax=ax2, color='#667eea')
    ax2.set_title("Compound Sentiment Score Distribution")
    ax2.set_xlabel("Compound Score")
    ax2.set_ylabel("Frequency")
    
    plt.tight_layout()
    return fig
