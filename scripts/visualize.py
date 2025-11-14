"""
Visualization utilities for diarization results
"""

import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import List, Dict
import numpy as np


def visualize_diarization(diarization_json: List[Dict], output_path: str = "diarization_timeline.png"):
    """Create timeline visualization of speaker diarization"""
    
    # Extract unique speakers
    speakers = list(set(seg["speaker"] for seg in diarization_json))
    speaker_colors = {spk: plt.cm.tab10(i) for i, spk in enumerate(speakers)}
    
    # Create figure
    fig, ax = plt.subplots(figsize=(16, 6))
    
    # Plot segments
    y_positions = {spk: i for i, spk in enumerate(speakers)}
    
    for segment in diarization_json:
        speaker = segment["speaker"]
        start = segment["start"]
        end = segment["end"]
        y_pos = y_positions[speaker]
        
        # Draw rectangle for segment
        rect = mpatches.Rectangle(
            (start, y_pos - 0.4),
            end - start,
            0.8,
            facecolor=speaker_colors[speaker],
            edgecolor='black',
            linewidth=0.5,
            alpha=0.7
        )
        ax.add_patch(rect)
        
        # Add text label if segment is long enough
        if end - start > 1.0:
            ax.text(
                start + (end - start) / 2,
                y_pos,
                segment.get("text", "")[:30],
                ha='center',
                va='center',
                fontsize=8,
                wrap=True
            )
    
    # Format axes
    ax.set_xlim(0, max(seg["end"] for seg in diarization_json))
    ax.set_ylim(-0.5, len(speakers) - 0.5)
    ax.set_xlabel("Time (seconds)", fontsize=12)
    ax.set_ylabel("Speaker", fontsize=12)
    ax.set_yticks(range(len(speakers)))
    ax.set_yticklabels(speakers)
    ax.set_title("Speaker Diarization Timeline", fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Add legend
    legend_elements = [
        mpatches.Patch(facecolor=speaker_colors[spk], label=spk)
        for spk in speakers
    ]
    ax.legend(handles=legend_elements, loc='upper right')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Visualization saved to {output_path}")
    
    return fig


def create_interactive_timeline(diarization_json: List[Dict], output_path: str = "diarization_timeline.html"):
    """Create interactive HTML timeline using Plotly"""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        
        # Extract unique speakers
        speakers = list(set(seg["speaker"] for seg in diarization_json))
        
        # Create figure
        fig = go.Figure()
        
        # Add segments for each speaker
        for i, speaker in enumerate(speakers):
            speaker_segments = [seg for seg in diarization_json if seg["speaker"] == speaker]
            
            for segment in speaker_segments:
                fig.add_trace(go.Scatter(
                    x=[segment["start"], segment["end"]],
                    y=[speaker, speaker],
                    mode='lines+markers',
                    name=speaker,
                    line=dict(width=20),
                    marker=dict(size=10),
                    text=f"{segment.get('text', '')}<br>"
                         f"Start: {segment['start']:.2f}s<br>"
                         f"End: {segment['end']:.2f}s<br>"
                         f"Confidence: {segment.get('confidence', 0):.2f}",
                    hovertemplate='%{text}<extra></extra>'
                ))
        
        # Update layout
        fig.update_layout(
            title="Speaker Diarization Timeline (Interactive)",
            xaxis_title="Time (seconds)",
            yaxis_title="Speaker",
            hovermode='closest',
            height=400 + len(speakers) * 50,
            showlegend=True
        )
        
        # Save HTML
        fig.write_html(output_path)
        print(f"Interactive visualization saved to {output_path}")
        
        return fig
    
    except ImportError:
        print("Plotly not available, falling back to matplotlib")
        return visualize_diarization(diarization_json, output_path.replace('.html', '.png'))


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python visualize.py <diarization.json> [output_path]")
        sys.exit(1)
    
    json_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "diarization_timeline.html"
    
    with open(json_path, 'r', encoding='utf-8') as f:
        diarization_json = json.load(f)
    
    create_interactive_timeline(diarization_json, output_path)

