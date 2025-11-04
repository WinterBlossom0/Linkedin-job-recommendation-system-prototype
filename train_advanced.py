"""
Train the advanced model with Thompson Sampling and Incremental Learning.
Run this to upgrade from basic to advanced model.
"""
import subprocess
import sys
import os

def main():
    print("""
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║     Advanced Model Training                                  ║
║     (Thompson Sampling + Incremental Learning)               ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝

Features:
✓ Bayesian Last Layer for exploration/exploitation
✓ Thompson Sampling for balanced recommendations
✓ Fisher Information Matrix for incremental learning
✓ Elastic Weight Consolidation (EWC) to prevent forgetting

Training time: ~10-15 minutes
""")
    
    # Check if embeddings exist
    if not os.path.exists('embeddings.pkl'):
        print("❌ Embeddings not found!")
        print("   Run: python embedding_model.py")
        sys.exit(1)
    
    input("Press Enter to start training...")
    
    print("\n" + "="*60)
    print("Training Advanced Model...")
    print("="*60 + "\n")
    
    # Train advanced model
    result = subprocess.run([sys.executable, "bayesian_ranker.py"])
    
    if result.returncode != 0:
        print("\n❌ Training failed!")
        sys.exit(1)
    
    print("""
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║              ✅ Advanced Model Trained!                      ║
║                                                              ║
║  Features enabled:                                           ║
║  • Thompson Sampling for exploration                         ║
║  • Bayesian uncertainty estimation                           ║
║  • Incremental learning ready                                ║
║  • Catastrophic forgetting prevention                        ║
║                                                              ║
║  Now run: python run.py                                      ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
""")

if __name__ == "__main__":
    main()
