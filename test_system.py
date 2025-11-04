"""
Quick test script to verify the recommendation system works.
"""
import json
from recommendation_engine import JobRecommendationEngine

# Load data
print("Loading data...")
with open("members.json", "r") as f:
    members = json.load(f)

with open("jobs.json", "r") as f:
    jobs = json.load(f)

with open("interactions.json", "r") as f:
    interactions = json.load(f)

print(f"Loaded {len(members)} members, {len(jobs)} jobs, {len(interactions)} interactions")

# Initialize engine
print("\nInitializing recommendation engine...")
engine = JobRecommendationEngine(members, jobs, interactions)

# Test recommendations for first member
test_member_id = members[0]["member_id"]
test_member = members[0]

print(f"\n{'='*60}")
print(f"Testing recommendations for: {test_member_id}")
print(f"Title: {test_member['current_title']}")
print(f"Location: {test_member['location']['city']}")
print(f"Skills: {', '.join(test_member['skills'][:5])}")
print(f"{'='*60}\n")

# Get recommendations
recommendations = engine.recommend(test_member_id, top_n=5)

print(f"Top 5 Recommendations:\n")
for i, rec in enumerate(recommendations, 1):
    job = rec["job"]
    reasons = engine.explain_recommendation(rec)
    
    print(f"{i}. {job['title']} at {job['company']}")
    print(f"   Location: {job['location']['city']}, {job['location']['country']}")
    print(f"   Score: {rec['score']:.3f}")
    print(f"   Reasons: {', '.join(reasons)}")
    print(f"   Skills: {', '.join(job['required_skills'][:3])}")
    if job['sponsored']:
        print(f"   [SPONSORED]")
    print()

print("✓ System test completed successfully!")
