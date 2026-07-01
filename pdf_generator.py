import os
from datetime import datetime

try:
    from reportlab.lib.pagesizes import letter
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether
    from reportlab.lib.colors import HexColor
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False

def generate_pdf_report(concept_title, transcript, semantic_results, fluency_results, overall_results, output_path):
    """
    Generates a structured PDF report for the evaluation results.
    Returns True if successful, False otherwise.
    """
    if not REPORTLAB_AVAILABLE:
        print("ReportLab is not installed. PDF report generation skipped.")
        return False

    try:
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        doc = SimpleDocTemplate(
            output_path,
            pagesize=letter,
            rightMargin=40,
            leftMargin=40,
            topMargin=40,
            bottomMargin=40
        )
        
        styles = getSampleStyleSheet()
        
        # Define custom color palette
        primary_color = HexColor("#1E293B")  # Charcoal Dark
        secondary_color = HexColor("#3B82F6")  # Premium Blue
        accent_color = HexColor("#10B981")  # Active Green
        bg_light = HexColor("#F8FAFC")  # Clean slate white
        text_dark = HexColor("#0F172A")
        
        # Modify existing styles to avoid crash due to adding duplicates
        title_style = ParagraphStyle(
            'DocTitle',
            parent=styles['Heading1'],
            fontName='Helvetica-Bold',
            fontSize=24,
            textColor=primary_color,
            spaceAfter=15
        )
        
        h1_style = ParagraphStyle(
            'SectionHeader',
            parent=styles['Heading2'],
            fontName='Helvetica-Bold',
            fontSize=16,
            textColor=primary_color,
            spaceBefore=15,
            spaceAfter=10,
            borderPadding=(0, 0, 2, 0),
            borderColor=secondary_color,
            borderWidth=1
        )
        
        body_style = ParagraphStyle(
            'ReportBody',
            parent=styles['Normal'],
            fontName='Helvetica',
            fontSize=10,
            textColor=text_dark,
            leading=14,
            spaceAfter=8
        )
        
        transcript_style = ParagraphStyle(
            'TranscriptBody',
            parent=styles['Code'],
            fontName='Helvetica-Oblique',
            fontSize=10,
            textColor=HexColor("#334155"),
            leading=14,
            spaceAfter=8
        )

        story = []
        
        # 1. Header Section
        story.append(Paragraph("Voice-Based Concept Understanding Analyser", title_style))
        story.append(Paragraph(f"<b>Assessment Report</b> | Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", body_style))
        story.append(Spacer(1, 15))
        
        # 2. Executive Summary Box (Table)
        score = overall_results["overall_score"]
        level = overall_results["comprehension_level"]
        feedback = overall_results["qualitative_feedback"]
        
        # Set level color
        level_color = "#10B981"  # green
        if "Moderate" in level:
            level_color = "#F59E0B"  # orange
        elif "Poor" in level:
            level_color = "#EF4444"  # red
            
        summary_html = f"""
        <b>Concept Evaluated:</b> {concept_title}<br/>
        <b>Overall Competency Score:</b> {score} / 100<br/>
        <b>Comprehension Category:</b> <font color="{level_color}"><b>{level}</b></font><br/>
        <b>Evaluation Feedback:</b> {feedback}
        """
        
        summary_table_data = [
            [Paragraph(summary_html, ParagraphStyle('SummaryStyle', parent=body_style, fontSize=11, leading=16))]
        ]
        
        summary_table = Table(summary_table_data, colWidths=[510])
        summary_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), bg_light),
            ('BOX', (0,0), (-1,-1), 1.5, secondary_color),
            ('TOPPADDING', (0,0), (-1,-1), 12),
            ('BOTTOMPADDING', (0,0), (-1,-1), 12),
            ('LEFTPADDING', (0,0), (-1,-1), 12),
            ('RIGHTPADDING', (0,0), (-1,-1), 12),
        ]))
        
        story.append(summary_table)
        story.append(Spacer(1, 15))
        
        # 3. Transcribed Explanation
        story.append(Paragraph("1. Speech-to-Text Transcription", h1_style))
        story.append(Paragraph(f"<i>\"{transcript if transcript.strip() else '[No speech detected or transcribed]'}\"</i>", transcript_style))
        story.append(Spacer(1, 15))
        
        # 4. Detailed Scores Breakdowns
        story.append(Paragraph("2. Assessment Score Metrics", h1_style))
        
        metrics_data = [
            [Paragraph("<b>Metric</b>", body_style), Paragraph("<b>Score / Value</b>", body_style), Paragraph("<b>Target Range / Description</b>", body_style)],
            [Paragraph("Semantic Understanding Score", body_style), Paragraph(f"{semantic_results['semantic_score']}%", body_style), Paragraph("70% weight. Measures S-BERT match with reference concept.", body_style)],
            [Paragraph("S-BERT Cosine Similarity", body_style), Paragraph(f"{semantic_results['raw_similarity_score']}%", body_style), Paragraph("Direct semantic overlap with reference explanation.", body_style)],
            [Paragraph("Keyword Coverage Score", body_style), Paragraph(f"{semantic_results['keyword_coverage_score']}%", body_style), Paragraph("Percentage of essential keywords mentioned.", body_style)],
            [Paragraph("Speech Fluency Score", body_style), Paragraph(f"{fluency_results['fluency_score']}%", body_style), Paragraph("30% weight. Measures speed, fillers, and hesitation patterns.", body_style)],
            [Paragraph("Speech Rate (Words per Min)", body_style), Paragraph(f"{fluency_results['words_per_minute']} WPM", body_style), Paragraph("Ideal speed: 110 - 160 WPM.", body_style)],
            [Paragraph("Pause Ratio", body_style), Paragraph(f"{int(fluency_results['pause_ratio'] * 100)}%", body_style), Paragraph("Ideal pause ratio: 10% - 25% for natural speech.", body_style)],
            [Paragraph("Filler Words Count", body_style), Paragraph(f"{fluency_results['total_fillers']} instances", body_style), Paragraph("Deduction applies if filler density is too high.", body_style)],
        ]
        
        metrics_table = Table(metrics_data, colWidths=[180, 100, 230])
        metrics_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), HexColor("#E2E8F0")),
            ('GRID', (0,0), (-1,-1), 0.5, HexColor("#CBD5E1")),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, bg_light]),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('TOPPADDING', (0,0), (-1,-1), 6),
            ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ]))
        
        story.append(metrics_table)
        story.append(Spacer(1, 15))
        
        # 5. Semantic Analysis
        story.append(Paragraph("3. Semantic Concept Analysis", h1_style))
        
        matched_str = ", ".join(semantic_results["matched_keywords"]) if semantic_results["matched_keywords"] else "None"
        missing_str = ", ".join(semantic_results["missing_keywords"]) if semantic_results["missing_keywords"] else "None"
        
        semantic_info = f"""
        <b>Core Keywords Matched:</b> <font color="#10B981"><b>{matched_str}</b></font><br/><br/>
        <b>Essential Keywords Missed:</b> <font color="#EF4444"><b>{missing_str}</b></font>
        """
        
        semantic_table = Table([[Paragraph(semantic_info, body_style)]], colWidths=[510])
        semantic_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), bg_light),
            ('BOX', (0,0), (-1,-1), 0.5, HexColor("#CBD5E1")),
            ('TOPPADDING', (0,0), (-1,-1), 10),
            ('BOTTOMPADDING', (0,0), (-1,-1), 10),
            ('LEFTPADDING', (0,0), (-1,-1), 10),
            ('RIGHTPADDING', (0,0), (-1,-1), 10),
        ]))
        
        story.append(semantic_table)
        story.append(Spacer(1, 15))
        
        # 6. Verbal Delivery & Fluency Recommendations
        story.append(Paragraph("4. Communication Skills & Recommendations", h1_style))
        
        # Generate dynamic recommendations
        recs = []
        
        # Check WPM
        wpm = fluency_results["words_per_minute"]
        if wpm > 160:
            recs.append("• <b>Speed:</b> You are speaking slightly fast (WPM > 160). Try to slow down to allow the listener to absorb complex points.")
        elif wpm < 110 and wpm > 0:
            recs.append("• <b>Speed:</b> Your speech rate is slow (WPM < 110). Try to build momentum by practicing explanations until they flow more naturally.")
        else:
            recs.append("• <b>Speed:</b> Excellent speaking pace! You are within the optimal 110-160 WPM range.")
            
        # Check Filler Words
        fillers = fluency_results["total_fillers"]
        if fillers > 4:
            filler_list = ", ".join([f"'{k}' ({v}x)" for k,v in fluency_results["filler_counts"].items()])
            recs.append(f"• <b>Hesitations:</b> You used a significant number of filler words: {filler_list}. Try replacing pauses filled with 'um' or 'like' with silent pauses to sound more authoritative.")
        else:
            recs.append("• <b>Hesitations:</b> Good control of filler words. Your speech is clean and professional.")
            
        # Check pauses
        pause = fluency_results["pause_ratio"]
        if pause > 0.25:
            recs.append("• <b>Pause Ratio:</b> You have a high percentage of silence/hesitations. Break down the concept into simpler sentences to decrease hesitation time.")
        elif pause < 0.05 and wpm > 0:
            recs.append("• <b>Pause Ratio:</b> Very low pause ratio. Remember to pause briefly at the end of sentences to let your ideas sink in.")
            
        # Check Keywords
        missing_count = len(semantic_results["missing_keywords"])
        if missing_count > 0:
            recs.append(f"• <b>Content:</b> You missed {missing_count} core technical terms. Make sure to explicitly define these keywords in your explanation.")
        else:
            recs.append("• <b>Content:</b> Excellent structural coverage. You mentioned all key terms expected of this concept!")

        recommendations_html = "<br/>".join(recs)
        
        story.append(Paragraph(recommendations_html, body_style))
        story.append(Spacer(1, 20))
        
        # Footer notice
        story.append(Paragraph("<font size='8' color='#94A3B8'>Disclaimer: This is an AI-generated assessment report created by the Voice-Based Concept Understanding Analyser application.</font>", body_style))
        
        # Build Document
        doc.build(story)
        return True
    except Exception as e:
        print(f"Error generating PDF report: {e}")
        return False
