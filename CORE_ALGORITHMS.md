# Core Recommendation System Code

Complete implementation code for the recommendation system algorithms.

---

## 1. BERT Embedding Generation (`embedding_model.py`)

```python
import torch
from transformers import BertTokenizer, BertModel
import numpy as np

class BERTEmbeddingGenerator:
    def __init__(self, model_name='bert-base-multilingual-cased'):
        print(f"Loading BERT model: {model_name}...")
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertModel.from_pretrained(model_name)
        self.model.eval()
        
        self.num_layers = 6
        self.embedding_dim = 768
        
        print(f"Model loaded: {self.num_layers} layers, {self.embedding_dim} dimensions")
        print(f"Parameters: ~{sum(p.numel() for p in self.model.parameters()) / 1e6:.0f}M")
    
    def _encode_text(self, text, max_length=128):
        inputs = self.tokenizer(
            text,
            return_tensors='pt',
            max_length=max_length,
            truncation=True,
            padding='max_length'
        )
        
        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)
        
        hidden_states = outputs.hidden_states[1:self.num_layers+1]
        stacked = torch.stack(hidden_states)
        layer_avg = stacked.mean(dim=0)
        
        attention_mask = inputs['attention_mask'].unsqueeze(-1)
        masked = layer_avg * attention_mask
        summed = masked.sum(dim=1)
        counts = attention_mask.sum(dim=1)
        embedding = summed / counts
        
        return embedding.squeeze(0).numpy()
    
    def generate_job_embedding(self, job):
        text = f"{job['title']}. {job['description']}. "
        text += f"Skills: {', '.join(job['required_skills'])}. "
        text += f"Company: {job['company']}. Industry: {job['industry']}. "
        text += f"Seniority: {job['seniority']}. Location: {job['location']['city']}."
        return self._encode_text(text)
    
    def generate_member_embedding(self, member):
        text = f"{member['current_title']}. "
        text += f"Skills: {', '.join(member['skills'])}. "
        text += f"Experience: {', '.join(member['past_titles'])}. "
        text += f"Industries: {', '.join(member['industries'])}. "
        text += f"Seniority: {member['seniority']}. "
        text += f"Education: {member['education']}."
        return self._encode_text(text)
```

---

## 2. Feature Engineering (`feature_engineering.py`)

```python
import numpy as np
import math
from datetime import datetime
from collections import Counter

def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
    return R * 2 * math.asin(math.sqrt(a))

def skill_overlap_score(member_skills, job_skills):
    member_set, job_set = set(member_skills), set(job_skills)
    if not job_set:
        return 0.0
    union = len(member_set | job_set)
    return len(member_set & job_set) / union if union > 0 else 0.0

def title_match_score(member_title, member_past_titles, job_title):
    if member_title.lower() == job_title.lower():
        return 1.0
    if job_title in member_past_titles:
        return 0.7
    member_words, job_words = set(member_title.lower().split()), set(job_title.lower().split())
    return 0.3 * len(member_words & job_words) / max(len(job_words), 1)

def seniority_match_score(member_seniority, job_seniority):
    levels = ["Entry", "Mid", "Senior", "Lead", "Principal", "Director"]
    try:
        return max(0, 1.0 - abs(levels.index(member_seniority) - levels.index(job_seniority)) * 0.2)
    except ValueError:
        return 0.5

def salary_alignment_score(member_min, member_max, job_min, job_max):
    if job_min is None or job_max is None:
        return 0.5
    overlap_min, overlap_max = max(member_min, job_min), min(member_max, job_max)
    if overlap_min <= overlap_max:
        return min(1.0, (overlap_max - overlap_min) / max(member_max - member_min, 1))
    return 0.0

def freshness_score(posted_at_str):
    days_old = (datetime.now() - datetime.fromisoformat(posted_at_str)).days
    return math.exp(-days_old / 30.0)

def compute_member_job_features(member, job, interactions_history=None):
    features = {}
    
    features["skill_overlap"] = skill_overlap_score(member["skills"], job["required_skills"])
    
    features["title_match"] = title_match_score(
        member["current_title"], 
        member["past_titles"], 
        job["title"]
    )
    
    features["seniority_match"] = seniority_match_score(member["seniority"], job["seniority"])
    
    features["distance_km"] = haversine_distance(
        member["location"]["lat"], member["location"]["lon"],
        job["location"]["lat"], job["location"]["lon"]
    )
    features["location_match"] = 1.0 if features["distance_km"] < 50 else math.exp(-features["distance_km"] / 1000)
    
    remote_pref = member["remote_preference"]
    features["remote_match"] = (
        1.0 if (remote_pref == "remote" and job["remote"]) or (remote_pref == "on-site" and not job["remote"])
        else 0.8 if remote_pref == "any" else 0.5
    )
    
    features["salary_alignment"] = salary_alignment_score(
        member["salary_min"], member["salary_max"],
        job.get("salary_min"), job.get("salary_max")
    )
    
    features["industry_match"] = 1.0 if job["industry"] in member["preferred_industries"] else 0.3
    
    features["freshness"] = freshness_score(job["posted_at"])
    features["company_reputation"] = job["company_reputation"]
    features["urgency"] = job["urgency_score"]
    
    features["member_engagement"] = member["engagement_score"]
    features["open_to_work"] = 1.0 if member["open_to_work"] else 0.0
    
    if interactions_history:
        member_interactions = [i for i in interactions_history if i["member_id"] == member["member_id"]]
        features["member_activity_count"] = len(member_interactions)
        features["job_popularity"] = sum(1 for i in interactions_history if i["job_id"] == job["job_id"])
        features["previously_viewed"] = 1.0 if any(i["job_id"] == job["job_id"] for i in member_interactions) else 0.0
    else:
        features["member_activity_count"] = features["job_popularity"] = features["previously_viewed"] = 0
    
    return features
```

---

## 3. Neural Ranking Model (`neural_ranker.py`)

```python
import torch
import torch.nn as nn
import torch.optim as optim

class RankingModel(nn.Module):
    def __init__(self, embedding_dim=768, feature_dim=15, hidden_dims=[256, 128, 64]):
        super(RankingModel, self).__init__()
        
        input_dim = embedding_dim * 2 + feature_dim
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.3))
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, member_emb, job_emb, features):
        x = torch.cat([member_emb, job_emb, features], dim=1)
        return self.network(x)

def train_model(model, train_loader, val_loader, epochs=10, lr=0.001):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on: {device}")
    
    model = model.to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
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
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'ranking_model.pth')
            print("Model saved!")
    
    return model
```

---

## 4. Bayesian Last Layer (`bayesian_ranker.py`)

```python
class BayesianLinearLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super(BayesianLinearLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        self.weight_mean = nn.Parameter(torch.zeros(out_features, in_features))
        self.register_buffer('weight_precision', torch.eye(in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.prior_precision = 1.0
        
    def forward(self, x, sample=False):
        if sample and self.training:
            weight = self._sample_weights()
        else:
            weight = self.weight_mean
        
        return torch.nn.functional.linear(x, weight, self.bias)
    
    def _sample_weights(self):
        try:
            posterior_cov = torch.inverse(self.weight_precision)
        except:
            posterior_cov = torch.inverse(self.weight_precision + 1e-6 * torch.eye(self.in_features).to(self.weight_precision.device))
        
        eps = torch.randn_like(self.weight_mean)
        L = torch.linalg.cholesky(posterior_cov)
        sampled_weight = self.weight_mean + (eps @ L.T)
        
        return sampled_weight
    
    def update_posterior(self, x, y, learning_rate=0.01):
        xtx = x.T @ x
        self.weight_precision = self.weight_precision + learning_rate * xtx
        
        pred = torch.nn.functional.linear(x, self.weight_mean, self.bias)
        error = y - pred
        
        try:
            precision_inv = torch.inverse(self.weight_precision)
        except:
            precision_inv = torch.inverse(self.weight_precision + 1e-6 * torch.eye(self.in_features).to(self.weight_precision.device))
        
        gradient = x.T @ error
        self.weight_mean.data += learning_rate * (precision_inv @ gradient).T

class AdvancedRankingModel(nn.Module):
    def __init__(self, embedding_dim=768, feature_dim=15, hidden_dims=[256, 128, 64]):
        super(AdvancedRankingModel, self).__init__()
        
        input_dim = embedding_dim * 2 + feature_dim
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.3))
            prev_dim = hidden_dim
        
        self.feature_extractor = nn.Sequential(*layers)
        self.bayesian_output = BayesianLinearLayer(prev_dim, 1)
        self.sigmoid = nn.Sigmoid()
        
        self.register_buffer('fisher_information', None)
        self.register_buffer('optimal_params', None)
    
    def forward(self, member_emb, job_emb, features, sample=False):
        x = torch.cat([member_emb, job_emb, features], dim=1)
        h = self.feature_extractor(x)
        logits = self.bayesian_output(h, sample=sample)
        return self.sigmoid(logits)
    
    def get_last_layer_input(self, member_emb, job_emb, features):
        x = torch.cat([member_emb, job_emb, features], dim=1)
        return self.feature_extractor(x)
    
    def compute_fisher_information(self, dataloader, device):
        self.eval()
        fisher = {}
        
        for name, param in self.named_parameters():
            fisher[name] = torch.zeros_like(param)
        
        for member_emb, job_emb, features, labels in dataloader:
            member_emb = member_emb.to(device)
            job_emb = job_emb.to(device)
            features = features.to(device)
            labels = labels.to(device)
            
            self.zero_grad()
            outputs = self(member_emb, job_emb, features)
            loss = nn.BCELoss()(outputs, labels)
            loss.backward()
            
            for name, param in self.named_parameters():
                if param.grad is not None:
                    fisher[name] += param.grad.data ** 2
        
        n_samples = len(dataloader.dataset)
        for name in fisher:
            fisher[name] /= n_samples
        
        self.fisher_information = fisher
        self.optimal_params = {name: param.clone().detach() 
                              for name, param in self.named_parameters()}
        
        print("✓ Fisher Information Matrix computed")
        return fisher
```

---

## 5. Incremental Learning (`bayesian_ranker.py`)

```python
class IncrementalTrainer:
    def __init__(self, model, device='cpu', ewc_lambda=1000.0, cold_weight=0.1):
        self.model = model
        self.device = device
        self.ewc_lambda = ewc_lambda
        self.cold_weight = cold_weight
        
    def ewc_loss(self):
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
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.BCELoss()
        
        best_val_loss = float('inf')
        
        for epoch in range(epochs):
            self.model.train()
            train_loss = 0.0
            ewc_loss_total = 0.0
            
            for member_emb, job_emb, features, labels in train_loader:
                member_emb = member_emb.to(self.device)
                job_emb = job_emb.to(self.device)
                features = features.to(self.device)
                labels = labels.to(self.device)
                
                optimizer.zero_grad()
                
                outputs = self.model(member_emb, job_emb, features, sample=True)
                loss = criterion(outputs, labels)
                
                ewc_penalty = self.ewc_loss()
                total_loss = loss + ewc_penalty
                
                total_loss.backward()
                optimizer.step()
                
                last_layer_input = self.model.get_last_layer_input(member_emb, job_emb, features)
                self.model.bayesian_output.update_posterior(
                    last_layer_input.detach(), 
                    labels, 
                    learning_rate=0.01
                )
                
                train_loss += loss.item()
                ewc_loss_total += ewc_penalty.item() if isinstance(ewc_penalty, torch.Tensor) else ewc_penalty
            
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
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(self.model.state_dict(), 'advanced_ranking_model.pth')
                print("✓ Model saved")
        
        return self.model
```

---

## 6. Three-Stage Pipeline (`recommendation_engine.py`)

```python
class JobRecommendationEngine:
    def __init__(self, members, jobs, interactions, use_neural=True):
        self.members = {m["member_id"]: m for m in members}
        self.jobs = {j["job_id"]: j for j in jobs}
        self.interactions = interactions
        self.use_neural = use_neural
        
        self.member_interactions = {}
        for interaction in interactions:
            mid = interaction["member_id"]
            if mid not in self.member_interactions:
                self.member_interactions[mid] = []
            self.member_interactions[mid].append(interaction)
        
        self.member_embeddings = None
        self.job_embeddings = None
        self.neural_model = None
        self.use_thompson_sampling = False
        
        if use_neural:
            if not os.path.exists('embeddings.pkl'):
                raise RuntimeError("Embeddings not found. Run: python embedding_model.py")
            if not os.path.exists('ranking_model.pth') and not os.path.exists('advanced_ranking_model.pth'):
                raise RuntimeError("Neural model not found. Run: python neural_ranker.py or python bayesian_ranker.py")
            
            self._load_embeddings()
            self._load_neural_model()
    
    def recommend(self, member_id, top_n=10):
        candidates = self.candidate_generation(member_id, top_k=50)
        if not candidates:
            return []
        ranked = self.rank_candidates(member_id, candidates)
        return self.post_process(ranked, top_n=top_n)
    
    def candidate_generation(self, member_id, top_k=50):
        member = self.members[member_id]
        candidates = []
        
        for job_id, job in self.jobs.items():
            if not self._passes_basic_filters(member, job):
                continue
            
            score = self._retrieval_score(member, job)
            candidates.append((job_id, score))
        
        candidates.sort(key=lambda x: x[1], reverse=True)
        return [job_id for job_id, _ in candidates[:top_k]]
    
    def _passes_basic_filters(self, member, job):
        member_history = self.member_interactions.get(member["member_id"], [])
        return not any(i["job_id"] == job["job_id"] and i["action"] == "apply" for i in member_history)
    
    def _retrieval_score(self, member, job):
        from feature_engineering import haversine_distance
        
        skill_overlap = len(set(member["skills"]) & set(job["required_skills"])) / max(len(job["required_skills"]), 1)
        score = skill_overlap * 3.0
        
        distance = haversine_distance(
            member["location"]["lat"], member["location"]["lon"],
            job["location"]["lat"], job["location"]["lon"]
        )
        score += 2.0 if distance < 50 else (1.0 if distance < 500 else 0)
        
        if member["remote_preference"] == "remote" and job["remote"]:
            score += 1.5
        if member["seniority"] == job["seniority"]:
            score += 1.0
        
        return score
    
    def rank_candidates(self, member_id, candidate_job_ids):
        member = self.members[member_id]
        scored_jobs = []
        
        for job_id in candidate_job_ids:
            job = self.jobs[job_id]
            features = compute_member_job_features(member, job, self.interactions)
            score = self._ranking_score(member_id, job_id, features)
            
            scored_jobs.append({
                "job_id": job_id,
                "score": score,
                "features": features,
                "job": job
            })
        
        scored_jobs.sort(key=lambda x: x["score"], reverse=True)
        return scored_jobs
    
    def _ranking_score(self, member_id, job_id, features):
        if not self.use_neural or not self.neural_model or not self.member_embeddings:
            raise RuntimeError("Neural model not loaded. Run: python embedding_model.py && python neural_ranker.py")
        
        try:
            member_emb = torch.FloatTensor(self.member_embeddings[member_id]).unsqueeze(0)
            job_emb = torch.FloatTensor(self.job_embeddings[job_id]).unsqueeze(0)
            
            feature_list = [
                features.get("skill_overlap", 0),
                features.get("seniority_match", 0),
                features.get("seniority_match", 0),
                features.get("remote_match", 0),
                features.get("remote_match", 0),
                features.get("distance_km", 0) / 1000.0,
                features.get("freshness", 0),
                features.get("company_reputation", 0),
                features.get("urgency", 0),
                features.get("member_engagement", 0),
                features.get("open_to_work", 0),
                0.5,
                features.get("industry_match", 0),
                0.5,
                0.5
            ]
            feature_tensor = torch.FloatTensor(feature_list).unsqueeze(0)
            
            with torch.no_grad():
                score = self.neural_model(member_emb, job_emb, feature_tensor)
            
            return float(score.item()) * 10
        except Exception as e:
            raise RuntimeError(f"Neural scoring failed: {e}")
    
    def post_process(self, ranked_jobs, top_n=10, diversity_weight=0.3):
        final_list, seen_companies, seen_industries = [], set(), set()
        
        for job_item in ranked_jobs:
            if len(final_list) >= top_n:
                break
            
            job = job_item["job"]
            diversity_penalty = (diversity_weight if job["company"] in seen_companies else 0) + \
                               (diversity_weight * 0.5 if job["industry"] in seen_industries else 0)
            
            job_item["adjusted_score"] = job_item["score"] - diversity_penalty
            final_list.append(job_item)
            seen_companies.add(job["company"])
            seen_industries.add(job["industry"])
        
        final_list.sort(key=lambda x: x.get("adjusted_score", x["score"]), reverse=True)
        return final_list[:top_n]
    
    def explain_recommendation(self, recommendation):
        features = recommendation["features"]
        
        reasons = [
            (features["skill_overlap"] > 0.5, f"Strong skill match ({features['skill_overlap']:.0%})"),
            (features["title_match"] > 0.7, "Title aligns with your experience"),
            (features["location_match"] > 0.8, "Close to your location"),
            (features["remote_match"] > 0.9, "Matches your remote preference"),
            (features["salary_alignment"] > 0.7, "Salary matches your expectations"),
            (features["freshness"] > 0.8, "Recently posted"),
            (features["company_reputation"] > 0.85, "Highly rated employer")
        ]
        
        result = [reason for condition, reason in reasons if condition]
        return result[:3] if result else ["Recommended based on your profile"]
```

---

This document contains the actual implementation code from the system.
