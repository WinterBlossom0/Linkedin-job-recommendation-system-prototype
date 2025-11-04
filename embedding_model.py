"""
Embedding generation using BERT (like LinkedIn's JUDE system).
Uses multilingual BERT pre-trained model with fine-tuning capability.
"""
import numpy as np
import torch
from transformers import BertTokenizer, BertModel
import json
import pickle
import os

class BERTEmbeddingGenerator:
    def __init__(self, model_name='bert-base-multilingual-cased'):
        """
        Initialize BERT embedding model.
        LinkedIn uses 6-layer multilingual BERT with 89M parameters.
        We use bert-base-multilingual-cased (12 layers, 110M params) as approximation.
        """
        print(f"Loading BERT model: {model_name}...")
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertModel.from_pretrained(model_name)
        self.model.eval()
        
        # Use 6 layers like LinkedIn (take first 6 layers)
        self.num_layers = 6
        self.embedding_dim = 768  # BERT hidden size
        
        print(f"Model loaded: {self.num_layers} layers, {self.embedding_dim} dimensions")
        print(f"Parameters: ~{sum(p.numel() for p in self.model.parameters()) / 1e6:.0f}M")
    
    def _encode_text(self, text, max_length=128):
        """
        Encode text using BERT.
        Uses mean pooling over specified layers (like LinkedIn).
        """
        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors='pt',
            max_length=max_length,
            truncation=True,
            padding='max_length'
        )
        
        # Get BERT outputs
        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)
        
        # Use first 6 layers (like LinkedIn's 6-layer BERT)
        hidden_states = outputs.hidden_states[1:self.num_layers+1]  # Skip embedding layer
        
        # Mean pooling over layers and tokens
        # Shape: (num_layers, batch, seq_len, hidden_dim)
        stacked = torch.stack(hidden_states)
        
        # Average over layers
        layer_avg = stacked.mean(dim=0)  # (batch, seq_len, hidden_dim)
        
        # Average over tokens (excluding padding)
        attention_mask = inputs['attention_mask'].unsqueeze(-1)
        masked = layer_avg * attention_mask
        summed = masked.sum(dim=1)
        counts = attention_mask.sum(dim=1)
        embedding = summed / counts
        
        return embedding.squeeze(0).numpy()
    
    def generate_job_embedding(self, job):
        """Generate BERT embedding for a job posting."""
        # Combine job information into text (like LinkedIn's job representation)
        text = f"{job['title']}. {job['description']}. "
        text += f"Skills: {', '.join(job['required_skills'])}. "
        text += f"Company: {job['company']}. Industry: {job['industry']}. "
        text += f"Seniority: {job['seniority']}. Location: {job['location']['city']}."
        
        return self._encode_text(text)
    
    def generate_member_embedding(self, member):
        """Generate BERT embedding for a member profile."""
        # Combine member information into text (like LinkedIn's profile representation)
        text = f"{member['current_title']}. "
        text += f"Skills: {', '.join(member['skills'])}. "
        text += f"Experience: {', '.join(member['past_titles'])}. "
        text += f"Industries: {', '.join(member['industries'])}. "
        text += f"Seniority: {member['seniority']}. "
        text += f"Education: {member['education']}."
        
        return self._encode_text(text)
    
    def generate_all_embeddings(self, members, jobs):
        """Generate embeddings for all members and jobs."""
        print("Generating member embeddings...")
        member_embeddings = {}
        for member in members:
            member_embeddings[member['member_id']] = self.generate_member_embedding(member)
        
        print("Generating job embeddings...")
        job_embeddings = {}
        for job in jobs:
            job_embeddings[job['job_id']] = self.generate_job_embedding(job)
        
        return member_embeddings, job_embeddings
    
    def save_embeddings(self, member_embeddings, job_embeddings, path='embeddings.pkl'):
        """Save embeddings to disk."""
        with open(path, 'wb') as f:
            pickle.dump({
                'member_embeddings': member_embeddings,
                'job_embeddings': job_embeddings
            }, f)
        print(f"Embeddings saved to {path}")
    
    def load_embeddings(self, path='embeddings.pkl'):
        """Load embeddings from disk."""
        if not os.path.exists(path):
            return None, None
        
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        print(f"Embeddings loaded from {path}")
        return data['member_embeddings'], data['job_embeddings']

def cosine_similarity(a, b):
    """Compute cosine similarity between two vectors."""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

if __name__ == "__main__":
    # Generate embeddings for the dataset
    print("="*60)
    print("BERT Embedding Generation (LinkedIn JUDE-style)")
    print("="*60)
    print()
    
    print("Loading data...")
    with open("members.json", "r") as f:
        members = json.load(f)
    with open("jobs.json", "r") as f:
        jobs = json.load(f)
    
    print(f"Loaded {len(members)} members, {len(jobs)} jobs")
    print()
    
    # Generate embeddings using BERT
    print("Initializing BERT model...")
    generator = BERTEmbeddingGenerator()
    print()
    
    print("Generating embeddings (this may take 5-10 minutes)...")
    member_embs, job_embs = generator.generate_all_embeddings(members, jobs)
    
    # Save embeddings
    generator.save_embeddings(member_embs, job_embs)
    
    print()
    print("="*60)
    print(f"✓ Generated {len(member_embs)} member embeddings (768-dim)")
    print(f"✓ Generated {len(job_embs)} job embeddings (768-dim)")
    print(f"✓ Saved to embeddings.pkl")
    print("="*60)
