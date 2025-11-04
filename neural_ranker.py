"""
Neural ranking model for job recommendations.
Implements a deep learning model similar to LinkedIn's ranking system.
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import Dataset, DataLoader
import pickle

class RankingModel(nn.Module):
    """Deep neural network for ranking jobs."""
    
    def __init__(self, embedding_dim=768, feature_dim=15, hidden_dims=[256, 128, 64]):
        super(RankingModel, self).__init__()
        
        # Input: concatenated [member_embedding, job_embedding, features]
        input_dim = embedding_dim * 2 + feature_dim
        
        # Build network layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.3))
            prev_dim = hidden_dim
        
        # Output layer (probability of application)
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, member_emb, job_emb, features):
        """Forward pass."""
        # Concatenate all inputs
        x = torch.cat([member_emb, job_emb, features], dim=1)
        return self.network(x)

class JobRecommendationDataset(Dataset):
    """Dataset for training the ranking model."""
    
    def __init__(self, interactions, member_embeddings, job_embeddings, members, jobs):
        self.interactions = interactions
        self.member_embeddings = member_embeddings
        self.job_embeddings = job_embeddings
        self.members = {m['member_id']: m for m in members}
        self.jobs = {j['job_id']: j for j in jobs}
    
    def __len__(self):
        return len(self.interactions)
    
    def __getitem__(self, idx):
        interaction = self.interactions[idx]
        member_id = interaction['member_id']
        job_id = interaction['job_id']
        
        # Get embeddings
        member_emb = self.member_embeddings[member_id]
        job_emb = self.job_embeddings[job_id]
        
        # Get features (simplified)
        member = self.members[member_id]
        job = self.jobs[job_id]
        features = self._compute_features(member, job)
        
        # Label: 1 if applied, 0 otherwise
        label = 1.0 if interaction['action'] == 'apply' else 0.0
        
        return (
            torch.FloatTensor(member_emb),
            torch.FloatTensor(job_emb),
            torch.FloatTensor(features),
            torch.FloatTensor([label])
        )
    
    def _compute_features(self, member, job):
        """Compute hand-crafted features."""
        from feature_engineering import (
            skill_overlap_score, seniority_match_score,
            haversine_distance, freshness_score
        )
        
        features = [
            skill_overlap_score(member['skills'], job['required_skills']),
            1.0 if member['seniority'] == job['seniority'] else 0.0,
            seniority_match_score(member['seniority'], job['seniority']),
            1.0 if job['remote'] else 0.0,
            1.0 if member['remote_preference'] == 'remote' else 0.0,
            haversine_distance(
                member['location']['lat'], member['location']['lon'],
                job['location']['lat'], job['location']['lon']
            ) / 1000.0,  # Normalize
            freshness_score(job['posted_at']),
            job['company_reputation'],
            job['urgency_score'],
            member['engagement_score'],
            1.0 if member['open_to_work'] else 0.0,
            member['experience_years'] / 20.0,  # Normalize
            1.0 if job['industry'] in member['preferred_industries'] else 0.0,
            (job['salary_min'] or 0) / 300000.0,  # Normalize
            (job['salary_max'] or 0) / 300000.0   # Normalize
        ]
        
        return features

def train_model(model, train_loader, val_loader, epochs=10, lr=0.001):
    """Train the ranking model."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on: {device}")
    
    model = model.to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        
        for member_emb, job_emb, features, labels in train_loader:
            member_emb = member_emb.to(device)
            job_emb = job_emb.to(device)
            features = features.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(member_emb, job_emb, features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        # Validation
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for member_emb, job_emb, features, labels in val_loader:
                member_emb = member_emb.to(device)
                job_emb = job_emb.to(device)
                features = features.to(device)
                labels = labels.to(device)
                
                outputs = model(member_emb, job_emb, features)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
        
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'ranking_model.pth')
            print("Model saved!")
    
    return model

if __name__ == "__main__":
    import json
    
    # Load data
    print("Loading data...")
    with open("members.json", "r") as f:
        members = json.load(f)
    with open("jobs.json", "r") as f:
        jobs = json.load(f)
    with open("interactions.json", "r") as f:
        interactions = json.load(f)
    
    # Load embeddings
    with open("embeddings.pkl", "rb") as f:
        data = pickle.load(f)
        member_embeddings = data['member_embeddings']
        job_embeddings = data['job_embeddings']
    
    # Create dataset
    dataset = JobRecommendationDataset(
        interactions, member_embeddings, job_embeddings, members, jobs
    )
    
    # Split train/val
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # Create and train model
    model = RankingModel(embedding_dim=768, feature_dim=15)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    trained_model = train_model(model, train_loader, val_loader, epochs=20)
    print("Training complete!")
