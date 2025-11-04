"""
One-click launcher for Job Recommendation System.
Starts the server and opens the web interface automatically.
"""
import os
import sys
import webbrowser
import time
from threading import Timer

def check_dependencies():
    """Check if required packages are installed."""
    required = ['flask', 'flask_cors']
    missing = []
    
    for package in required:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)
    
    if missing:
        print("❌ Missing dependencies!")
        print(f"   Please run: pip install flask flask-cors numpy")
        sys.exit(1)

def check_data_files():
    """Check if data files exist, generate if needed."""
    data_files = ['members.json', 'jobs.json', 'interactions.json']
    missing = [f for f in data_files if not os.path.exists(f)]
    
    if missing:
        print("📊 Generating data files...")
        try:
            from data_generator import main as generate_data
            generate_data()
            print("✅ Data generated successfully!\n")
        except Exception as e:
            print(f"❌ Error generating data: {e}")
            sys.exit(1)

def check_ml_models():
    """Check if ML models are trained, train if needed."""
    embeddings_exist = os.path.exists('embeddings.pkl')
    basic_model_exists = os.path.exists('ranking_model.pth')
    advanced_model_exists = os.path.exists('advanced_ranking_model.pth')
    model_exists = basic_model_exists or advanced_model_exists
    
    if not embeddings_exist or not model_exists:
        print("\n" + "="*60)
        print("🤖 ML Models Not Found - Starting Training")
        print("="*60)
        print("\nThis is a one-time setup (~10 minutes)")
        print("The models will be saved and reused in future runs.\n")
        
        # Generate embeddings
        if not embeddings_exist:
            print("📊 Step 1/2: Generating embeddings...")
            print("   (This takes 2-3 minutes)\n")
            try:
                import subprocess
                result = subprocess.run([sys.executable, "embedding_model.py"], 
                                      capture_output=False, text=True)
                if result.returncode != 0:
                    print("❌ Embedding generation failed!")
                    sys.exit(1)
                print("\n✅ Embeddings generated!\n")
            except Exception as e:
                print(f"❌ Error generating embeddings: {e}")
                sys.exit(1)
        
        # Train model
        if not model_exists:
            print("🧠 Step 2/2: Training neural ranking model...")
            print("   (This takes 5-10 minutes)\n")
            try:
                import subprocess
                result = subprocess.run([sys.executable, "neural_ranker.py"], 
                                      capture_output=False, text=True)
                if result.returncode != 0:
                    print("❌ Model training failed!")
                    sys.exit(1)
                print("\n✅ Model trained!\n")
            except Exception as e:
                print(f"❌ Error training model: {e}")
                sys.exit(1)
        
        print("="*60)
        print("✅ ML Setup Complete!")
        print("="*60)
        print()

def open_browser():
    """Open the web interface in default browser."""
    try:
        html_path = os.path.abspath('index.html')
        
        # Check if file exists
        if not os.path.exists(html_path):
            print(f"⚠️  Warning: index.html not found")
            print("   Please open index.html manually")
            return
        
        # Use OS-specific method (most reliable)
        if os.name == 'nt':  # Windows
            os.startfile(html_path)
        else:
            # For Mac/Linux, use webbrowser module
            html_path = html_path.replace('\\', '/')
            webbrowser.open(f'file:///{html_path}')
        
        print(f"✅ Browser opened!")
    except Exception as e:
        print(f"⚠️  Could not open browser: {e}")
        print(f"   Please manually double-click: index.html")

def main():
    """Main launcher function."""
    # Change to script directory if not already there
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    print("=" * 60)
    print("🚀 JOB RECOMMENDATION SYSTEM LAUNCHER")
    print("=" * 60)
    print()
    print(f"📁 Working directory: {os.getcwd()}")
    print()
    
    # Check if we're in the right directory
    if not os.path.exists('index.html'):
        print("❌ Error: index.html not found!")
        print("   Something is wrong with the installation")
        print(f"   Current directory: {os.getcwd()}")
        sys.exit(1)
    
    # Check dependencies
    print("🔍 Checking dependencies...")
    check_dependencies()
    print("✅ All dependencies installed\n")
    
    # Check data files
    print("🔍 Checking data files...")
    check_data_files()
    print("✅ Data files ready\n")
    
    # Check ML models
    print("🔍 Checking ML models...")
    check_ml_models()
    print("✅ ML models ready\n")
    
    # Schedule browser to open after 2 seconds
    print("🌐 Opening web interface in 2 seconds...")
    Timer(2.0, open_browser).start()
    
    print("🚀 Starting server on http://localhost:5000")
    print("=" * 60)
    print()
    print("✅ Server is running!")
    print("📱 Browser will open automatically with the web interface")
    print()
    print("💡 TIP: Press Ctrl+C to stop the server")
    print("📝 NOTE: If browser doesn't open, manually open index.html")
    print()
    
    # Import and run server
    try:
        from server import app
        app.run(debug=False, port=5000, use_reloader=False)
    except KeyboardInterrupt:
        print("\n\n👋 Server stopped. Goodbye!")
    except Exception as e:
        print(f"\n❌ Error starting server: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
    
