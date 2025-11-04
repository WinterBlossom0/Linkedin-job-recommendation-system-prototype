"""
Flask API server for job recommendations.
Provides REST endpoints for the web interface.
"""
from flask import Flask, jsonify, request
from flask_cors import CORS
import json
from recommendation_engine import JobRecommendationEngine

app = Flask(__name__)
CORS(app)

# Load data
print("Loading data...")
try:
    with open("members.json", "r") as f:
        members = json.load(f)

    with open("jobs.json", "r") as f:
        jobs = json.load(f)

    with open("interactions.json", "r") as f:
        interactions = json.load(f)
except FileNotFoundError as e:
    print(f"❌ Error: Data files not found!")
    print(f"   Run: python data_generator.py")
    exit(1)

# Initialize recommendation engine
print("Initializing recommendation engine...")
try:
    engine = JobRecommendationEngine(members, jobs, interactions)
    print("✅ Recommendation engine initialized!")
except RuntimeError as e:
    print(f"\n❌ Error: {e}")
    print(f"\n📝 Setup required:")
    print(f"   1. python embedding_model.py")
    print(f"   2. python neural_ranker.py")
    print(f"\n   Or run: python setup.py")
    exit(1)

@app.route("/api/members", methods=["GET"])
def get_members():
    """Get list of all members."""
    return jsonify([{
        "member_id": m["member_id"], "current_title": m["current_title"],
        "location": m["location"]["city"], "seniority": m["seniority"]
    } for m in members])

@app.route("/api/member/<member_id>", methods=["GET"])
def get_member(member_id):
    """Get detailed member profile."""
    member = engine.members.get(member_id)
    if not member:
        return jsonify({"error": "Member not found"}), 404
    return jsonify(member)

@app.route("/api/recommendations/<member_id>", methods=["GET"])
def get_recommendations(member_id):
    """Get job recommendations for a member."""
    member = engine.members.get(member_id)
    if not member:
        return jsonify({"error": "Member not found"}), 404
    
    top_n = request.args.get("top_n", default=10, type=int)
    recommendations = engine.recommend(member_id, top_n=top_n)
    
    result = []
    for i, rec in enumerate(recommendations):
        job = rec["job"]
        
        # Handle salary safely
        salary_min = job.get("salary_min")
        salary_max = job.get("salary_max")
        if salary_min is not None and salary_max is not None:
            salary_range = f"${int(salary_min):,} - ${int(salary_max):,}"
        else:
            salary_range = "Not disclosed"
        
        result.append({
            "rank": i + 1,
            "job_id": job["job_id"],
            "title": job["title"],
            "company": job["company"],
            "location": f"{job['location']['city']}, {job['location']['country']}",
            "seniority": job["seniority"],
            "employment_type": job["employment_type"],
            "remote": job["remote"],
            "salary_range": salary_range,
            "posted_at": job["posted_at"][:10],
            "score": round(rec["score"], 3),
            "reasons": engine.explain_recommendation(rec),
            "required_skills": job["required_skills"][:5]
        })
    
    return jsonify({
        "member_id": member_id,
        "member_name": f"{member['current_title']} in {member['location']['city']}",
        "recommendations": result
    })

@app.route("/api/stats", methods=["GET"])
def get_stats():
    """Get system statistics."""
    return jsonify({
        "total_members": len(members),
        "total_jobs": len(jobs),
        "total_interactions": len(interactions),
        "active_jobs": sum(1 for j in jobs if not j.get("expired", False))
    })

@app.route("/favicon.ico")
def favicon():
    return "", 204

@app.route("/", methods=["GET"])
def home():
    return """
    <html>
    <head>
        <title>Job Recommendation API - Server Running</title>
        <style>
            body { font-family: Arial, sans-serif; padding: 40px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: #333; }
            .container { max-width: 800px; margin: 0 auto; background: white; padding: 40px; border-radius: 10px; box-shadow: 0 4px 20px rgba(0,0,0,0.2); }
            h1 { color: #667eea; margin-bottom: 10px; }
            .status { background: #d4edda; color: #155724; padding: 15px; border-radius: 5px; margin: 20px 0; border-left: 4px solid #28a745; }
            .warning { background: #fff3cd; color: #856404; padding: 20px; border-radius: 5px; margin: 20px 0; border-left: 4px solid #ffc107; }
            .action { background: #667eea; color: white; padding: 20px; border-radius: 5px; margin: 20px 0; font-size: 18px; text-align: center; }
            .code { background: #f8f9fa; padding: 10px; border-radius: 3px; font-family: monospace; display: inline-block; }
            ul { line-height: 2; }
            a { color: #667eea; text-decoration: none; }
            a:hover { text-decoration: underline; }
            .emoji { font-size: 24px; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🎯 Job Recommendation System</h1>
            
            <div class="status">
                <strong>✅ Server Status: RUNNING</strong><br>
                API is active on http://localhost:5000
            </div>
            
            <div class="warning">
                <h2>⚠️ You're in the wrong place!</h2>
                <p>This is the <strong>API server</strong> (backend only).</p>
                <p>You need to open the <strong>web interface</strong> (frontend).</p>
            </div>
            
            <div class="action">
                <div class="emoji">👉</div>
                <h2 style="margin: 10px 0;">NEXT STEP:</h2>
                <p style="margin: 10px 0; font-size: 20px;">Open <span class="code" style="background: rgba(255,255,255,0.2); color: white;">index.html</span> in your browser</p>
                <p style="margin: 10px 0; font-size: 14px;">(Double-click the file or drag it into your browser)</p>
            </div>
            
            <h3>Why?</h3>
            <ul>
                <li><strong>http://localhost:5000</strong> = Backend API (data only, no interface)</li>
                <li><strong>index.html</strong> = Frontend UI (the actual interface you use)</li>
            </ul>
            
            <h3>Think of it like:</h3>
            <ul>
                <li>🏭 <strong>Server</strong> = Factory (makes the data)</li>
                <li>🖥️ <strong>index.html</strong> = Store (where you interact)</li>
            </ul>
            <p>You don't shop at the factory - you shop at the store!</p>
            
            <hr style="margin: 30px 0; border: none; border-top: 1px solid #ddd;">
            
            <h3>API Endpoints (for developers):</h3>
            <ul>
                <li><a href="/api/stats">/api/stats</a> - System statistics</li>
                <li><a href="/api/members">/api/members</a> - List all members</li>
                <li>/api/member/&lt;id&gt; - Get member details</li>
                <li>/api/recommendations/&lt;id&gt; - Get recommendations</li>
            </ul>
            
            <div style="margin-top: 30px; padding: 20px; background: #f8f9fa; border-radius: 5px; text-align: center;">
                <p><strong>Need help?</strong> Read <span class="code">CORRECT_WAY.txt</span> or <span class="code">TROUBLESHOOTING.md</span></p>
            </div>
        </div>
    </body>
    </html>
    """

if __name__ == "__main__":
    print("\n" + "="*50)
    print("Job Recommendation Server Starting...")
    print("API available at: http://localhost:5000")
    print("="*50 + "\n")
    app.run(debug=True, port=5000)
