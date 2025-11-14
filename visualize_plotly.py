import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd


def create_compression_charts_plotly(df_results):
    """Create interactive compression comparison charts using Plotly."""
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Compression Ratio Comparison', 'Compression Time Comparison'),
        specs=[[{'type': 'bar'}, {'type': 'bar'}]]
    )
    
    algorithms = df_results['Algorithm']
    compression_ratios = df_results['Compression Ratio']
    compression_times = df_results['Compression Time (s)']
    
    colors = ['#4CAF50', '#2196F3', '#FFC107']
    
    # Compression Ratio
    fig.add_trace(
        go.Bar(
            x=algorithms,
            y=compression_ratios,
            name='Compression Ratio',
            marker_color=colors,
            text=[f'{r:.2f}%' for r in compression_ratios],
            textposition='outside',
            hovertemplate='<b>%{x}</b><br>Ratio: %{y:.2f}%<extra></extra>'
        ),
        row=1, col=1
    )
    
    # Compression Time
    fig.add_trace(
        go.Bar(
            x=algorithms,
            y=compression_times,
            name='Compression Time',
            marker_color=colors,
            text=[f'{t:.4f}s' for t in compression_times],
            textposition='outside',
            hovertemplate='<b>%{x}</b><br>Time: %{y:.4f}s<extra></extra>'
        ),
        row=1, col=2
    )
    
    fig.update_xaxes(title_text="Algorithm", row=1, col=1)
    fig.update_xaxes(title_text="Algorithm", row=1, col=2)
    fig.update_yaxes(title_text="Compression Ratio (%)", row=1, col=1)
    fig.update_yaxes(title_text="Time (seconds)", row=1, col=2)
    
    fig.update_layout(
        height=400,
        showlegend=False,
        template='plotly_white',
        title_text="Compression Performance Analysis",
        title_x=0.5
    )
    
    return fig


def create_sentiment_distribution_plotly(sentiment_df):
    """Create interactive sentiment distribution charts."""
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Sentiment Category Distribution', 'Compound Score Distribution'),
        specs=[[{'type': 'bar'}, {'type': 'histogram'}]]
    )
    
    # Count plot
    sentiment_counts = sentiment_df['Overall'].value_counts()
    colors_map = {'Positive': '#4CAF50', 'Neutral': '#FFC107', 'Negative': '#F44336'}
    
    fig.add_trace(
        go.Bar(
            x=sentiment_counts.index,
            y=sentiment_counts.values,
            marker_color=[colors_map.get(cat, '#999') for cat in sentiment_counts.index],
            text=sentiment_counts.values,
            textposition='outside',
            hovertemplate='<b>%{x}</b><br>Count: %{y}<extra></extra>'
        ),
        row=1, col=1
    )
    
    # Histogram
    fig.add_trace(
        go.Histogram(
            x=sentiment_df['compound'],
            nbinsx=20,
            marker_color='#667eea',
            hovertemplate='Score Range: %{x}<br>Count: %{y}<extra></extra>'
        ),
        row=1, col=2
    )
    
    fig.update_xaxes(title_text="Sentiment", row=1, col=1)
    fig.update_xaxes(title_text="Compound Score", row=1, col=2)
    fig.update_yaxes(title_text="Count", row=1, col=1)
    fig.update_yaxes(title_text="Frequency", row=1, col=2)
    
    fig.update_layout(
        height=400,
        showlegend=False,
        template='plotly_white',
        title_text="Sentiment Analysis Visualization",
        title_x=0.5
    )
    
    return fig


def create_sentiment_timeline_plotly(sentiment_df, date_column=None):
    """Create sentiment trend over time visualization."""
    if date_column and date_column in sentiment_df.columns:
        # Convert to datetime if not already
        sentiment_df[date_column] = pd.to_datetime(sentiment_df[date_column], errors='coerce')
        sentiment_df = sentiment_df.dropna(subset=[date_column])
        sentiment_df = sentiment_df.sort_values(date_column)
        
        fig = go.Figure()
        
        # Compound score line
        fig.add_trace(go.Scatter(
            x=sentiment_df[date_column],
            y=sentiment_df['compound'],
            mode='lines+markers',
            name='Compound Score',
            line=dict(color='#667eea', width=2),
            marker=dict(size=6),
            hovertemplate='Date: %{x}<br>Score: %{y:.3f}<extra></extra>'
        ))
        
        # Add threshold lines
        fig.add_hline(y=0.05, line_dash="dash", line_color="green", 
                     annotation_text="Positive Threshold", annotation_position="right")
        fig.add_hline(y=-0.05, line_dash="dash", line_color="red",
                     annotation_text="Negative Threshold", annotation_position="right")
        fig.add_hline(y=0, line_dash="dot", line_color="gray")
        
        fig.update_layout(
            title="Sentiment Trend Over Time",
            xaxis_title="Date",
            yaxis_title="Compound Sentiment Score",
            template='plotly_white',
            height=400,
            hovermode='x unified'
        )
        
        return fig
    else:
        # If no date column, create index-based trend
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            y=sentiment_df['compound'],
            mode='lines+markers',
            name='Compound Score',
            line=dict(color='#667eea', width=2),
            marker=dict(size=4),
            hovertemplate='Index: %{x}<br>Score: %{y:.3f}<extra></extra>'
        ))
        
        fig.add_hline(y=0.05, line_dash="dash", line_color="green")
        fig.add_hline(y=-0.05, line_dash="dash", line_color="red")
        
        fig.update_layout(
            title="Sentiment Progression",
            xaxis_title="Document Index",
            yaxis_title="Compound Sentiment Score",
            template='plotly_white',
            height=400
        )
        
        return fig


def create_topic_distribution_plotly(topics_df):
    """Create interactive topic distribution visualization."""
    if topics_df.empty:
        return None
    
    fig = go.Figure()
    
    # Create bar chart for topics
    fig.add_trace(go.Bar(
        x=topics_df['Topic'],
        y=[100 - i*15 for i in range(len(topics_df))],  # Simulated relevance
        text=topics_df['Top Words'],
        textposition='outside',
        marker_color='#667eea',
        hovertemplate='<b>%{x}</b><br>Keywords: %{text}<extra></extra>'
    ))
    
    fig.update_layout(
        title="Topic Distribution",
        xaxis_title="Topics",
        yaxis_title="Relevance Score",
        template='plotly_white',
        height=400
    )
    
    return fig


def create_batch_summary_plotly(batch_results_df):
    """Create visualization for batch processing results."""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            'Compression Ratios by File',
            'Sentiment Distribution',
            'Processing Time by File',
            'Space Saved'
        ),
        specs=[
            [{'type': 'bar'}, {'type': 'pie'}],
            [{'type': 'bar'}, {'type': 'bar'}]
        ]
    )
    
    successful = batch_results_df[batch_results_df['status'] == 'success']
    
    if len(successful) == 0:
        return None
    
    # Compression ratios
    fig.add_trace(
        go.Bar(
            x=successful['file_name'],
            y=successful['best_ratio'],
            marker_color='#4CAF50',
            name='Compression Ratio',
            hovertemplate='<b>%{x}</b><br>Ratio: %{y:.2f}%<extra></extra>'
        ),
        row=1, col=1
    )
    
    # Sentiment pie chart
    sentiment_counts = successful['sentiment_overall'].value_counts()
    fig.add_trace(
        go.Pie(
            labels=sentiment_counts.index,
            values=sentiment_counts.values,
            marker_colors=['#4CAF50', '#FFC107', '#F44336'],
            hovertemplate='<b>%{label}</b><br>Count: %{value}<extra></extra>'
        ),
        row=1, col=2
    )
    
    # Processing time
    fig.add_trace(
        go.Bar(
            x=successful['file_name'],
            y=successful['compression_time'] + successful['sentiment_time'],
            marker_color='#2196F3',
            name='Total Time',
            hovertemplate='<b>%{x}</b><br>Time: %{y:.2f}s<extra></extra>'
        ),
        row=2, col=1
    )
    
    # Space saved
    space_saved = successful['original_size'] - successful['compressed_size']
    fig.add_trace(
        go.Bar(
            x=successful['file_name'],
            y=space_saved,
            marker_color='#667eea',
            name='Space Saved',
            hovertemplate='<b>%{x}</b><br>Saved: %{y:,} bytes<extra></extra>'
        ),
        row=2, col=2
    )
    
    fig.update_xaxes(title_text="Files", row=1, col=1)
    fig.update_xaxes(title_text="Files", row=2, col=1)
    fig.update_xaxes(title_text="Files", row=2, col=2)
    
    fig.update_yaxes(title_text="Ratio (%)", row=1, col=1)
    fig.update_yaxes(title_text="Time (s)", row=2, col=1)
    fig.update_yaxes(title_text="Bytes", row=2, col=2)
    
    fig.update_layout(
        height=700,
        showlegend=False,
        template='plotly_white',
        title_text="Batch Processing Summary",
        title_x=0.5
    )
    
    return fig
