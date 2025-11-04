"""
Advanced Neural Ranking Model with Bayesian Last Layer and Thompson Sampling.
Implements LinkedIn's exploration/exploitation strategy.
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import Dataset, DataLoader
import pickle

class BayesianLinearLayer(nn.Module):
    """Bayesian linear layer for Thompson Sampling."""
    
    def __init__(self, in_features, out_features):
        super(BayesianLinearLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Weight mean and precision (inverse covariance)
        self.weight_mean = nn.Parameter(torch.zeros(out_features, in_features))
        self.register_buffer('weight_precision', torch.eye(in_features))
        
        # Bias
        self.bias = nn.Parameter(torch.zeros(out_features))
        
        # Prior precision (regularization)
        self.prior_precision = 1.0
        
    def forward(self, x, sample=False):
        """Forward pass with optional Thompson Sampling."""
        if sample and self.training:
            # Thompson Sampling: sample weights from posterior
            weight = self._sample_weights()
        else:
            # Use mean weights
            weight = self.weight_mean
        
        return torch.nn.functional.linear(x, weight, self.bias)
    
    def _sample_weights(self):
        """Sample weights from posterior distribution."""
        # Posterior covariance (inverse of precision)
        try:
            posterior_cov = torch.inverse(self.weight_precision)
        except:
            # Add small diagonal for numerical stability
            posterior_cov = torch.inverse(self.weight_precision + 1e-6 * torch.eye(self.in_features).to(self.weight_precision.device))
        
        # Sample from multivariate normal
        eps = torch.randn_like(self.weight_mean)
        L = torch.linalg.cholesky(posterior_cov)
        sampled_weight = self.weight_mean + (eps @ L.T)
        
        return sampled_weight
    
    def update_posterior(self, x, y, learning_rate=0.01):
        """Update posterior using Bayesian linear regression."""
        # x: (batch, in_features)
        # y: (batch, out_features)
        
        # Update precision matrix (Sherman-Morrison formula for efficiency)
        # P_new = P_old + x^T x
        xtx = x.T @ x
        self.weight_precision = self.weight_precision + learning_rate * xtx
        
        # Update weight mean using gradient
        # w_new = w_old + P^-1 x^T (y - x w_old)
        pred = torch.nn.functional.linear(x, self.weight_mean, self.bias)
        error = y - pred
        
        try:
            precision_inv = torch.inverse(self.weight_precision)
        except:
            precision_inv = torch.inverse(self.weight_precision + 1e-6 * torch.eye(self.in_features).to(self.weight_precision.device))
        
        gradient = x.T @ error
        self.weight_mean.data += learning_rate * (precision_inv @ gradient).T

class AdvancedRankingModel(nn.Module):
    """Neural ranking model with Bayesian last layer for Thompson Sampling."""
    
    def __init__(self, embedding_dim=768, feature_dim=15, hidden_dims=[256, 128, 64]):
        super(AdvancedRankingModel, self).__init__()
        
        input_dim = embedding_dim * 2 + feature_dim
        
        # Standard neural network layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.3))
            prev_dim = hidden_dim
        
        self.feature_extractor = nn.Sequential(*layers)
        
        # Bayesian last layer for Thompson Sampling
        self.bayesian_output = BayesianLinearLayer(prev_dim, 1)
        self.sigmoid = nn.Sigmoid()
        
        # For incremental learning
        self.register_buffer('fisher_information', None)
        self.register_buffer('optimal_params', None)
    
    def forward(self, member_emb, job_emb, features, sample=False):
        """Forward pass with optional Thompson Sampling."""
        x = torch.cat([member_emb, job_emb, features], dim=1)
        h = self.feature_extractor(x)
        logits = self.bayesian_output(h, sample=sample)
        return self.sigmoid(logits)
    
    def get_last_layer_input(self, member_emb, job_emb, features):
        """Get input to last layer (for Bayesian updates)."""
        x = torch.cat([member_emb, job_emb, features], dim=1)
        return self.feature_extractor(x)
    
    def compute_fisher_information(self, dataloader, device):
        """Compute Fisher Information Matrix for incremental learning."""
        self.eval()
        fisher = {}
        
        # Initialize Fisher matrix
        for name, param in self.named_parameters():
            fisher[name] = torch.zeros_like(param)
        
        # Compute Fisher as expectation of squared gradients
        for member_emb, job_emb, features, labels in dataloader:
            member_emb = member_emb.to(device)
            job_emb = job_emb.to(device)
            features = features.to(device)
            labels = labels.to(device)
            
            self.zero_grad()
            outputs = self(member_emb, job_emb, features)
            loss = nn.BCELoss()(outputs, labels)
            loss.backward()
            
            # Accumulate squared gradients
            for name, param in self.named_parameters():
                if param.grad is not None:
                    fisher[name] += param.grad.data ** 2
        
        # Average over dataset
        n_samples = len(dataloader.dataset)
        for name in fisher:
            fisher[name] /= n_samples
        
        # Store as buffer
        self.fisher_information = fisher
        
        # Store optimal parameters
        self.optimal_params = {name: param.clone().detach() 
                              for name, param in self.named_parameters()}
        
        print("✓ Fisher Information Matrix computed")
        return fisher

class IncrementalTrainer:
    """Trainer with incremental learning and catastrophic forgetting prevention."""
    
    def __init__(self, model, device='cpu', ewc_lambda=1000.0, cold_weight=0.1):
        self.model = model
        self.device = device
        self.ewc_lambda = ewc_lambda  # EWC regularization strength
        self.cold_weight = cold_weight  # Weight for cold-start model
        
    def ewc_loss(self):
        """Elastic Weight Consolidation loss to prevent catastrophic forgetting."""
        if self.model.fisher_information is None:
            return 0.0
        
        loss = 0.0
        for name, param in self.model.named_parameters():
            if name in self.model.fisher_information:
                fisher = self.model.fisher_information[name]
                optimal = self.model.optimal_params[name]
                loss += (fisher * (param - optimal) ** 2).sum()
        
        return self.ewc_lambda * loss
    
    def train_incremental(self, train_loader, val_loader, epochs=10, lr=0.001):
        """Train with incremental learning and EWC regularization."""
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.BCELoss()
        
        best_val_loss = float('inf')
        
        for epoch in range(epochs):
            # Training
            self.model.train()
            train_loss = 0.0
            ewc_loss_total = 0.0
            
            for member_emb, job_emb, features, labels in train_loader:
                member_emb = member_emb.to(self.device)
                job_emb = job_emb.to(self.device)
                features = features.to(self.device)
                labels = labels.to(self.device)
                
                optimizer.zero_grad()
                
                # Forward pass with Thompson Sampling during training
                outputs = self.model(member_emb, job_emb, features, sample=True)
                
                # Standard loss
                loss = criterion(outputs, labels)
                
                # Add EWC regularization
                ewc_penalty = self.ewc_loss()
                total_loss = loss + ewc_penalty
                
                total_loss.backward()
                optimizer.step()
                
                # Update Bayesian posterior
                last_layer_input = self.model.get_last_layer_input(member_emb, job_emb, features)
                self.model.bayesian_output.update_posterior(
                    last_layer_input.detach(), 
                    labels, 
                    learning_rate=0.01
                )
                
                train_loss += loss.item()
                ewc_loss_total += ewc_penalty.item() if isinstance(ewc_penalty, torch.Tensor) else ewc_penalty
            
            # Validation
            self.model.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                for member_emb, job_emb, features, labels in val_loader:
                    member_emb = member_emb.to(self.device)
                    job_emb = job_emb.to(self.device)
                    features = features.to(self.device)
                    labels = labels.to(self.device)
                    
                    outputs = self.model(member_emb, job_emb, features, sample=False)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item()
            
            train_loss /= len(train_loader)
            val_loss /= len(val_loader)
            ewc_loss_avg = ewc_loss_total / len(train_loader)
            
            print(f"Epoch {epoch+1}/{epochs} - Train: {train_loss:.4f}, Val: {val_loss:.4f}, EWC: {ewc_loss_avg:.4f}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(self.model.state_dict(), 'advanced_ranking_model.pth')
                print("✓ Model saved")
        
        return self.model

if __name__ == "__main__":
    import json
    from neural_ranker import JobRecommendationDataset
    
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
    
    # Split
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # Create advanced model
    print("\nCreating advanced model with Bayesian last layer...")
    model = AdvancedRankingModel(embedding_dim=768, feature_dim=15)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train with incremental learning
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    trainer = IncrementalTrainer(model, device=device)
    
    print("\nTraining with Thompson Sampling and EWC...")
    trained_model = trainer.train_incremental(train_loader, val_loader, epochs=20)
    
    # Compute Fisher Information for future incremental updates
    print("\nComputing Fisher Information Matrix...")
    trained_model.compute_fisher_information(train_loader, device)
    
    print("\n✓ Advanced training complete!")
    print("  - Thompson Sampling: Enabled")
    print("  - Bayesian Last Layer: Trained")
    print("  - Fisher Information: Computed")
    print("  - Ready for incremental learning!")
