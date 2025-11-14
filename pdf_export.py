from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from datetime import datetime
import io
import matplotlib.pyplot as plt
import pandas as pd


def create_pdf_report(data_dict, filename="report.pdf"):
    """
    Create a comprehensive PDF report.
    
    Args:
        data_dict: Dictionary containing all report data
        filename: Output filename
        
    Returns:
        bytes: PDF file bytes
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=0.5*inch, bottomMargin=0.5*inch)
    story = []
    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#667eea'),
        spaceAfter=30,
        alignment=TA_CENTER
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=16,
        textColor=colors.HexColor('#667eea'),
        spaceAfter=12,
        spaceBefore=12
    )
    
    # Title
    story.append(Paragraph("Sentiment-Driven Compression Hub", title_style))
    story.append(Paragraph("Analysis Report", styles['Heading2']))
    story.append(Spacer(1, 0.2*inch))
    
    # Metadata
    metadata_text = f"""
    <b>Generated:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}<br/>
    <b>File Name:</b> {data_dict.get('file_name', 'N/A')}<br/>
    <b>Analysis Type:</b> {data_dict.get('analysis_type', 'Compression & Sentiment')}
    """
    story.append(Paragraph(metadata_text, styles['Normal']))
    story.append(Spacer(1, 0.3*inch))
    
    # Executive Summary
    if 'summary' in data_dict:
        story.append(Paragraph("Executive Summary", heading_style))
        story.append(Paragraph(data_dict['summary'], styles['Normal']))
        story.append(Spacer(1, 0.2*inch))
    
    # Compression Results
    if 'compression_results' in data_dict:
        story.append(Paragraph("Compression Analysis", heading_style))
        
        comp_data = data_dict['compression_results']
        table_data = [['Algorithm', 'Original Size', 'Compressed Size', 'Ratio', 'Time (s)']]
        
        for _, row in comp_data.iterrows():
            table_data.append([
                row['Algorithm'],
                f"{row['Original Size']:,} bytes",
                f"{row['Compressed Size']:,} bytes",
                f"{row['Compression Ratio']:.2f}%",
                f"{row['Compression Time (s)']:.4f}"
            ])
        
        table = Table(table_data, colWidths=[1.5*inch, 1.5*inch, 1.5*inch, 1*inch, 1*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#667eea')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        
        story.append(table)
        story.append(Spacer(1, 0.3*inch))
    
    # Sentiment Analysis
    if 'sentiment_results' in data_dict:
        story.append(Paragraph("Sentiment Analysis", heading_style))
        
        sent_data = data_dict['sentiment_results']
        sentiment_text = f"""
        <b>Overall Sentiment:</b> {sent_data.get('overall', 'N/A')}<br/>
        <b>Compound Score:</b> {sent_data.get('compound', 0):.4f}<br/>
        <b>Positive:</b> {sent_data.get('pos', 0):.3f} | 
        <b>Neutral:</b> {sent_data.get('neu', 0):.3f} | 
        <b>Negative:</b> {sent_data.get('neg', 0):.3f}
        """
        story.append(Paragraph(sentiment_text, styles['Normal']))
        story.append(Spacer(1, 0.2*inch))
    
    # Topic Modeling
    if 'topics' in data_dict:
        story.append(Paragraph("Topic Analysis", heading_style))
        
        topics_data = data_dict['topics']
        if not topics_data.empty:
            topic_table_data = [['Topic', 'Keywords']]
            for _, row in topics_data.iterrows():
                # Handle both 'Keywords' and 'Top Words' column names
                keywords = row.get('Keywords', row.get('Top Words', 'N/A'))
                topic_table_data.append([row['Topic'], keywords])
            
            topic_table = Table(topic_table_data, colWidths=[1.5*inch, 5*inch])
            topic_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#667eea')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 12),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            
            story.append(topic_table)
            story.append(Spacer(1, 0.2*inch))
    
    # Statistics
    if 'statistics' in data_dict:
        story.append(Paragraph("Text Statistics", heading_style))
        stats = data_dict['statistics']
        stats_text = f"""
        <b>Word Count:</b> {stats.get('word_count', 0):,}<br/>
        <b>Character Count:</b> {stats.get('char_count', 0):,}<br/>
        <b>Line Count:</b> {stats.get('line_count', 0):,}<br/>
        <b>Average Word Length:</b> {stats.get('avg_word_length', 0):.2f}
        """
        story.append(Paragraph(stats_text, styles['Normal']))
    
    # Footer
    story.append(Spacer(1, 0.5*inch))
    footer_text = """
    <para align=center>
    <font size=8 color='gray'>
    Generated by Sentiment-Driven Compression Hub v2.0<br/>
    Made with ❤️ by Team_18
    </font>
    </para>
    """
    story.append(Paragraph(footer_text, styles['Normal']))
    
    # Build PDF
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()
