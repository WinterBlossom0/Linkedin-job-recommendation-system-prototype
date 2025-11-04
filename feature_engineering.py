"""
Feature engineering for job recommendation system.
Computes member, job, and interaction features for ranking.
"""
import numpy as np
from datetime import datetime
from collections import Counter
import math

def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate distance between two geo-coordinates in km."""
    R = 6371  # Earth radius in km
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
    return R * 2 * math.asin(math.sqrt(a))

def skill_overlap_score(member_skills, job_skills):
    """Calculate Jaccard similarity between skill sets."""
    member_set, job_set = set(member_skills), set(job_skills)
    if not job_set:
        return 0.0
    union = len(member_set | job_set)
    return len(member_set & job_set) / union if union > 0 else 0.0

def title_match_score(member_title, member_past_titles, job_title):
    """Score title relevance."""
    if member_title.lower() == job_title.lower():
        return 1.0
    if job_title in member_past_titles:
        return 0.7
    # Partial match
    member_words, job_words = set(member_title.lower().split()), set(job_title.lower().split())
    return 0.3 * len(member_words & job_words) / max(len(job_words), 1)

def seniority_match_score(member_seniority, job_seniority):
    """Score seniority alignment."""
    levels = ["Entry", "Mid", "Senior", "Lead", "Principal", "Director"]
    try:
        return max(0, 1.0 - abs(levels.index(member_seniority) - levels.index(job_seniority)) * 0.2)
    except ValueError:
        return 0.5

def salary_alignment_score(member_min, member_max, job_min, job_max):
    """Score salary range overlap."""
    if job_min is None or job_max is None:
        return 0.5
    overlap_min, overlap_max = max(member_min, job_min), min(member_max, job_max)
    if overlap_min <= overlap_max:
        return min(1.0, (overlap_max - overlap_min) / max(member_max - member_min, 1))
    return 0.0

def freshness_score(posted_at_str):
    """Score job freshness (newer = higher)."""
    days_old = (datetime.now() - datetime.fromisoformat(posted_at_str)).days
    return math.exp(-days_old / 30.0)

def compute_member_job_features(member, job, interactions_history=None):
    """Compute all features for a member-job pair."""
    features = {}
    
    # Skill overlap
    features["skill_overlap"] = skill_overlap_score(member["skills"], job["required_skills"])
    
    # Title match
    features["title_match"] = title_match_score(
        member["current_title"], 
        member["past_titles"], 
        job["title"]
    )
    
    # Seniority match
    features["seniority_match"] = seniority_match_score(member["seniority"], job["seniority"])
    
    # Location distance
    features["distance_km"] = haversine_distance(
        member["location"]["lat"], member["location"]["lon"],
        job["location"]["lat"], job["location"]["lon"]
    )
    features["location_match"] = 1.0 if features["distance_km"] < 50 else math.exp(-features["distance_km"] / 1000)
    
    # Remote preference
    remote_pref = member["remote_preference"]
    features["remote_match"] = (
        1.0 if (remote_pref == "remote" and job["remote"]) or (remote_pref == "on-site" and not job["remote"])
        else 0.8 if remote_pref == "any" else 0.5
    )
    
    # Salary alignment
    features["salary_alignment"] = salary_alignment_score(
        member["salary_min"], member["salary_max"],
        job.get("salary_min"), job.get("salary_max")
    )
    
    # Industry match
    features["industry_match"] = 1.0 if job["industry"] in member["preferred_industries"] else 0.3
    
    # Job features
    features["freshness"] = freshness_score(job["posted_at"])
    features["company_reputation"] = job["company_reputation"]
    features["urgency"] = job["urgency_score"]
    
    # Member features
    features["member_engagement"] = member["engagement_score"]
    features["open_to_work"] = 1.0 if member["open_to_work"] else 0.0
    
    # Interaction features
    if interactions_history:
        member_interactions = [i for i in interactions_history if i["member_id"] == member["member_id"]]
        features["member_activity_count"] = len(member_interactions)
        features["job_popularity"] = sum(1 for i in interactions_history if i["job_id"] == job["job_id"])
        features["previously_viewed"] = 1.0 if any(i["job_id"] == job["job_id"] for i in member_interactions) else 0.0
    else:
        features["member_activity_count"] = features["job_popularity"] = features["previously_viewed"] = 0
    
    return features

def feature_vector(features):
    """Convert feature dict to numpy array."""
    return np.array([features[k] for k in sorted(features.keys())])
