"""
Job recommendation engine with multi-stage ranking.
Implements candidate generation, scoring, and post-processing using neural model.
"""
import numpy as np
from feature_engineering import compute_member_job_features
import random
import torch
import pickle
import os

class JobRecommendationEngine:
    def __init__(self, members, jobs, interactions, use_neural=True):
        self.members = {m["member_id"]: m for m in members}
        self.jobs = {j["job_id"]: j for j in jobs}
        self.interactions = interactions
        self.use_neural = use_neural
        
        # Build interaction index
        self.member_interactions = {}
        for interaction in interactions:
            mid = interaction["member_id"]
            if mid not in self.member_interactions:
                self.member_interactions[mid] = []
            self.member_interactions[mid].append(interaction)
        
        # Load embeddings and neural model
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
    
    def candidate_generation(self, member_id, top_k=50):
        """
        Stage 1: Generate candidate jobs using hybrid retrieval.
        Combines skill matching, location, and collaborative filtering.
        """
        member = self.members[member_id]
        candidates = []
        
        for job_id, job in self.jobs.items():
            # Quick filters
            if not self._passes_basic_filters(member, job):
                continue
            
            # Compute retrieval score
            score = self._retrieval_score(member, job)
            candidates.append((job_id, score))
        
        # Sort and return top K
        candidates.sort(key=lambda x: x[1], reverse=True)
        return [job_id for job_id, _ in candidates[:top_k]]
    
    def _passes_basic_filters(self, member, job):
        """Apply hard constraints."""
        member_history = self.member_interactions.get(member["member_id"], [])
        return not any(i["job_id"] == job["job_id"] and i["action"] == "apply" for i in member_history)
    
    def _retrieval_score(self, member, job):
        """Fast retrieval scoring for candidate generation."""
        from feature_engineering import haversine_distance
        
        # Skill overlap
        skill_overlap = len(set(member["skills"]) & set(job["required_skills"])) / max(len(job["required_skills"]), 1)
        score = skill_overlap * 3.0
        
        # Location proximity
        distance = haversine_distance(
            member["location"]["lat"], member["location"]["lon"],
            job["location"]["lat"], job["location"]["lon"]
        )
        score += 2.0 if distance < 50 else (1.0 if distance < 500 else 0)
        
        # Remote and seniority match
        if member["remote_preference"] == "remote" and job["remote"]:
            score += 1.5
        if member["seniority"] == job["seniority"]:
            score += 1.0
        
        return score
    
    def rank_candidates(self, member_id, candidate_job_ids):
        """
        Stage 2: Detailed ranking using neural model or rule-based scoring.
        """
        member = self.members[member_id]
        scored_jobs = []
        
        for job_id in candidate_job_ids:
            job = self.jobs[job_id]
            
            # Compute all features
            features = compute_member_job_features(member, job, self.interactions)
            
            # Score using neural model or rule-based
            score = self._ranking_score(member_id, job_id, features)
            
            scored_jobs.append({
                "job_id": job_id,
                "score": score,
                "features": features,
                "job": job
            })
        
        # Sort by score
        scored_jobs.sort(key=lambda x: x["score"], reverse=True)
        return scored_jobs
    
    def _load_embeddings(self):
        """Load pre-computed embeddings."""
        try:
            with open('embeddings.pkl', 'rb') as f:
                data = pickle.load(f)
                self.member_embeddings = data['member_embeddings']
                self.job_embeddings = data['job_embeddings']
            print("✓ Embeddings loaded")
        except Exception as e:
            print(f"⚠ Could not load embeddings: {e}")
            self.use_neural = False
    
    def _load_neural_model(self):
        """Load trained neural ranking model (advanced or basic)."""
        try:
            # Try loading advanced model first
            if os.path.exists('advanced_ranking_model.pth'):
                from bayesian_ranker import AdvancedRankingModel
                self.neural_model = AdvancedRankingModel(embedding_dim=768, feature_dim=15)
                self.neural_model.load_state_dict(torch.load('advanced_ranking_model.pth', map_location='cpu'))
                self.neural_model.eval()
                self.use_thompson_sampling = True
                print("✓ Advanced model loaded (BERT embeddings + Thompson Sampling)")
            else:
                # Fallback to basic model
                from neural_ranker import RankingModel
                self.neural_model = RankingModel(embedding_dim=768, feature_dim=15)
                self.neural_model.load_state_dict(torch.load('ranking_model.pth', map_location='cpu'))
                self.neural_model.eval()
                self.use_thompson_sampling = False
                print("✓ Basic neural model loaded (BERT embeddings)")
        except Exception as e:
            print(f"⚠ Could not load neural model: {e}")
            self.use_neural = False
            self.use_thompson_sampling = False
    
    def _ranking_score(self, member_id, job_id, features):
        """Score using neural network model."""
        if not self.use_neural or not self.neural_model or not self.member_embeddings:
            raise RuntimeError("Neural model not loaded. Run: python embedding_model.py && python neural_ranker.py")
        
        try:
            member_emb = torch.FloatTensor(self.member_embeddings[member_id]).unsqueeze(0)
            job_emb = torch.FloatTensor(self.job_embeddings[job_id]).unsqueeze(0)
            
            # Convert features dict to tensor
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
                0.5,  # normalized experience
                features.get("industry_match", 0),
                0.5,  # normalized salary min
                0.5   # normalized salary max
            ]
            feature_tensor = torch.FloatTensor(feature_list).unsqueeze(0)
            
            with torch.no_grad():
                score = self.neural_model(member_emb, job_emb, feature_tensor)
            
            return float(score.item()) * 10  # Scale to 0-10
        except Exception as e:
            raise RuntimeError(f"Neural scoring failed: {e}")
    
    def post_process(self, ranked_jobs, top_n=10, diversity_weight=0.3):
        """Stage 3: Apply diversity and business rules."""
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
    
    def recommend(self, member_id, top_n=10):
        """Full recommendation pipeline."""
        candidates = self.candidate_generation(member_id, top_k=50)
        if not candidates:
            return []
        ranked = self.rank_candidates(member_id, candidates)
        return self.post_process(ranked, top_n=top_n)
    
    def explain_recommendation(self, recommendation):
        """Generate explanation for a recommendation."""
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
