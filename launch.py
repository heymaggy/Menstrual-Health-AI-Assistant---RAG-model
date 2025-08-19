#!/usr/bin/env python3
"""
Launch Menstrual Health AI Assistant
===================================

Simple launcher for the menstrual health AI web interface.
"""

import subprocess
import sys
import os

def main():
    """Launch the web interface"""
    print("Launching Menstrual Health AI Assistant")
    print("=" * 50)
    
    # Path to the web UI
    web_ui_path = os.path.join("menstrual_ai", "web", "clean_web_ui.py")
    
    if not os.path.exists(web_ui_path):
        print(f"Error: Web UI not found at {web_ui_path}")
        return
    
    print("Starting web interface...")
    print("Opening at: http://localhost:8501")
    print("Press Ctrl+C to stop")
    print("-" * 50)
    
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            web_ui_path, 
            "--server.port", "8501"
        ])
    except KeyboardInterrupt:
        print("\n\nGoodbye!")
    except Exception as e:
        print(f"\nError: {e}")

if __name__ == "__main__":
    main()
