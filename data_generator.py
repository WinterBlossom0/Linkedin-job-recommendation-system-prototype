"""
Synthetic data generator for job recommendation system.
Creates realistic member profiles, job postings, and interaction history.
"""
import json
import random
import numpy as np
from datetime import datetime, timedelta

# Seed for reproducibility
random.seed(42)
np.random.seed(42)

# Comprehensive domain data for realistic profiles
SKILLS = {
    "programming": ["Python", "Java", "JavaScript", "TypeScript", "C++", "Go", "Rust", "Ruby", "PHP", "Swift", "Kotlin"],
    "frontend": ["React", "Vue.js", "Angular", "HTML5", "CSS3", "Tailwind", "Next.js", "Redux", "Webpack"],
    "backend": ["Node.js", "Django", "Flask", "Spring Boot", "Express.js", "FastAPI", "Ruby on Rails"],
    "data": ["SQL", "NoSQL", "MongoDB", "PostgreSQL", "MySQL", "Redis", "Elasticsearch", "Cassandra"],
    "ml_ai": ["Machine Learning", "Deep Learning", "TensorFlow", "PyTorch", "Scikit-learn", "NLP", "Computer Vision", "MLOps"],
    "cloud": ["AWS", "Azure", "GCP", "Docker", "Kubernetes", "Terraform", "CloudFormation", "Serverless"],
    "devops": ["CI/CD", "Jenkins", "GitLab CI", "GitHub Actions", "Ansible", "Chef", "Puppet"],
    "data_science": ["Data Analysis", "Statistics", "R", "Pandas", "NumPy", "Jupyter", "Tableau", "Power BI"],
    "soft_skills": ["Leadership", "Communication", "Problem Solving", "Agile", "Scrum", "Project Management", "Team Collaboration"],
    "tools": ["Git", "JIRA", "Confluence", "Slack", "VS Code", "IntelliJ", "Postman"]
}

JOB_TITLES = {
    "entry": ["Junior Software Engineer", "Associate Data Analyst", "Junior Frontend Developer", "QA Engineer", "Technical Support Engineer"],
    "mid": ["Software Engineer", "Data Analyst", "Frontend Developer", "Backend Developer", "DevOps Engineer", "Product Designer"],
    "senior": ["Senior Software Engineer", "Senior Data Scientist", "Senior Full Stack Developer", "Senior DevOps Engineer", "Lead QA Engineer"],
    "lead": ["Lead Software Engineer", "Lead Data Scientist", "Technical Lead", "Engineering Team Lead", "Principal Engineer"],
    "principal": ["Principal Engineer", "Principal Data Scientist", "Staff Engineer", "Distinguished Engineer"],
    "management": ["Engineering Manager", "Senior Engineering Manager", "Director of Engineering", "VP of Engineering", "CTO"]
}

INDUSTRIES = [
    "Technology", "Financial Services", "Healthcare", "E-commerce", "Education Technology",
    "Media & Entertainment", "Consulting", "Manufacturing", "Retail", "Telecommunications",
    "Cybersecurity", "Fintech", "Biotech", "Gaming", "SaaS", "Cloud Computing"
]

COMPANIES = [
    "TechCorp", "DataSystems Inc", "CloudNine Solutions", "InnovateLabs", "FutureWorks AI",
    "AlphaTech", "BetaSoft", "Gamma Analytics", "Delta Digital", "Epsilon AI",
    "Zeta Cloud", "Eta Systems", "Theta Ventures", "Iota Innovate", "Kappa Dev",
    "Lambda Labs", "Mu Technologies", "Nu Software", "Xi Computing", "Omicron Data"
]

CITIES = [
    ("San Francisco", "USA", 37.7749, -122.4194),
    ("New York", "USA", 40.7128, -74.0060),
    ("London", "UK", 51.5074, -0.1278),
    ("Berlin", "Germany", 52.5200, 13.4050),
    ("Toronto", "Canada", 43.6532, -79.3832),
    ("Singapore", "Singapore", 1.3521, 103.8198),
    ("Seattle", "USA", 47.6062, -122.3321),
    ("Austin", "USA", 30.2672, -97.7431),
    ("Boston", "USA", 42.3601, -71.0589),
    ("Amsterdam", "Netherlands", 52.3676, 4.9041),
    ("Sydney", "Australia", -33.8688, 151.2093),
    ("Tokyo", "Japan", 35.6762, 139.6503),
    ("Bangalore", "India", 12.9716, 77.5946),
    ("Tel Aviv", "Israel", 32.0853, 34.7818),
    ("Paris", "France", 48.8566, 2.3522)
]

SENIORITY_LEVELS = ["Entry", "Mid", "Senior", "Lead", "Principal", "Director"]

EDUCATION_LEVELS = ["Bachelor", "Master", "PhD", "Bootcamp", "Self-taught"]

UNIVERSITIES = [
    "Stanford University", "MIT", "UC Berkeley", "Carnegie Mellon", "Harvard",
    "University of Toronto", "Imperial College London", "ETH Zurich", "NUS",
    "IIT Delhi", "University of Washington", "Georgia Tech", "Cornell"
]

CERTIFICATIONS = [
    "AWS Certified Solutions Architect", "Google Cloud Professional", "Azure Administrator",
    "Certified Kubernetes Administrator", "PMP", "Scrum Master", "Data Science Certification"
]

def generate_members(n=100):
    """Generate realistic member profiles with diverse backgrounds."""
    members = []
    
    for i in range(n):
        # Determine seniority level first (affects other attributes)
        seniority = random.choice(SENIORITY_LEVELS)
        seniority_idx = SENIORITY_LEVELS.index(seniority)
        
        # Experience years based on seniority
        exp_ranges = {
            "Entry": (0, 2),
            "Mid": (2, 5),
            "Senior": (5, 10),
            "Lead": (8, 15),
            "Principal": (12, 20),
            "Director": (15, 25)
        }
        exp_min, exp_max = exp_ranges[seniority]
        experience_years = random.randint(exp_min, exp_max)
        
        # Select appropriate job title for seniority
        if seniority == "Entry":
            current_title = random.choice(JOB_TITLES["entry"])
            past_titles = []
        elif seniority == "Mid":
            current_title = random.choice(JOB_TITLES["mid"])
            past_titles = random.sample(JOB_TITLES["entry"], random.randint(1, 2))
        elif seniority == "Senior":
            current_title = random.choice(JOB_TITLES["senior"])
            past_titles = random.sample(JOB_TITLES["mid"] + JOB_TITLES["entry"], random.randint(2, 3))
        elif seniority == "Lead":
            current_title = random.choice(JOB_TITLES["lead"])
            past_titles = random.sample(JOB_TITLES["senior"] + JOB_TITLES["mid"], random.randint(2, 4))
        elif seniority == "Principal":
            current_title = random.choice(JOB_TITLES["principal"])
            past_titles = random.sample(JOB_TITLES["lead"] + JOB_TITLES["senior"], random.randint(3, 4))
        else:  # Director
            current_title = random.choice(JOB_TITLES["management"])
            past_titles = random.sample(JOB_TITLES["lead"] + JOB_TITLES["principal"], random.randint(3, 5))
        
        # Build skill set based on role
        all_skills = []
        if "Data" in current_title or "ML" in current_title or "AI" in current_title:
            all_skills.extend(SKILLS["programming"][:3])
            all_skills.extend(SKILLS["ml_ai"])
            all_skills.extend(SKILLS["data_science"])
            all_skills.extend(SKILLS["data"][:2])
        elif "DevOps" in current_title or "Cloud" in current_title:
            all_skills.extend(SKILLS["programming"][:2])
            all_skills.extend(SKILLS["cloud"])
            all_skills.extend(SKILLS["devops"])
        elif "Frontend" in current_title:
            all_skills.extend(SKILLS["programming"][:2])
            all_skills.extend(SKILLS["frontend"])
            all_skills.extend(SKILLS["tools"][:3])
        elif "Backend" in current_title:
            all_skills.extend(SKILLS["programming"][:3])
            all_skills.extend(SKILLS["backend"])
            all_skills.extend(SKILLS["data"][:3])
        else:  # Full stack or general
            all_skills.extend(SKILLS["programming"][:4])
            all_skills.extend(SKILLS["frontend"][:3])
            all_skills.extend(SKILLS["backend"][:2])
            all_skills.extend(SKILLS["data"][:2])
        
        # Add soft skills for senior+ roles
        if seniority_idx >= 2:
            all_skills.extend(random.sample(SKILLS["soft_skills"], random.randint(2, 4)))
        
        # Select final skills (more for senior roles)
        num_skills = min(len(all_skills), random.randint(8 + seniority_idx * 2, 15 + seniority_idx * 3))
        skills = random.sample(all_skills, num_skills)
        
        # Location and demographics
        city, country, lat, lon = random.choice(CITIES)
        
        # Education (higher for senior roles)
        if seniority_idx >= 4:
            education = random.choice(["Master", "PhD", "Master"])
        elif seniority_idx >= 2:
            education = random.choice(["Bachelor", "Master", "Bachelor"])
        else:
            education = random.choice(EDUCATION_LEVELS)
        
        university = random.choice(UNIVERSITIES) if education in ["Bachelor", "Master", "PhD"] else None
        
        # Salary based on seniority and location
        base_salary = {
            "Entry": (60, 90),
            "Mid": (90, 130),
            "Senior": (130, 180),
            "Lead": (160, 220),
            "Principal": (200, 280),
            "Director": (250, 400)
        }
        sal_min, sal_max = base_salary[seniority]
        
        # Adjust for location (SF/NYC higher)
        if city in ["San Francisco", "New York"]:
            sal_min = int(sal_min * 1.3)
            sal_max = int(sal_max * 1.3)
        
        # Industries based on experience
        num_industries = min(3, 1 + experience_years // 5)
        industries = random.sample(INDUSTRIES, num_industries)
        
        # Certifications for experienced professionals
        certifications = []
        if seniority_idx >= 2 and random.random() > 0.5:
            certifications = random.sample(CERTIFICATIONS, random.randint(1, 3))
        
        # Bio/summary
        bio = f"Experienced {current_title} with {experience_years} years in {', '.join(industries[:2])}. "
        bio += f"Specialized in {', '.join(skills[:3])}. "
        if certifications:
            bio += f"Certified in {certifications[0]}."
        
        member = {
            "member_id": f"M{i:04d}",
            "name": f"Professional {i+1}",  # Placeholder
            "current_title": current_title,
            "past_titles": past_titles,
            "skills": skills,
            "seniority": seniority,
            "experience_years": experience_years,
            "education": education,
            "university": university,
            "certifications": certifications,
            "bio": bio,
            "industries": industries,
            "preferred_industries": random.sample(INDUSTRIES, random.randint(2, 4)),
            "location": {"city": city, "country": country, "lat": lat, "lon": lon},
            "open_to_work": random.choice([True, False, True]) if seniority_idx < 4 else False,
            "remote_preference": random.choice(["remote", "hybrid", "on-site", "any"]),
            "salary_min": sal_min * 1000,
            "salary_max": sal_max * 1000,
            "engagement_score": random.uniform(0.3, 1.0),
            "profile_completeness": random.uniform(0.7, 1.0),
            "connections": random.randint(50, 2000),
            "recommendations_received": random.randint(0, 20)
        }
        members.append(member)
    
    return members

def generate_jobs(n=200):
    """Generate realistic job postings with detailed descriptions."""
    jobs = []
    base_date = datetime.now()
    
    job_descriptions = {
        "Software Engineer": "Design, develop, and maintain scalable software solutions. Collaborate with cross-functional teams to deliver high-quality products.",
        "Data Scientist": "Analyze complex datasets, build predictive models, and derive actionable insights. Work with stakeholders to solve business problems using data.",
        "DevOps Engineer": "Build and maintain CI/CD pipelines, manage cloud infrastructure, and ensure system reliability. Automate deployment processes.",
        "Product Manager": "Define product strategy, prioritize features, and work with engineering teams to deliver customer value. Conduct market research and user interviews.",
        "Frontend Developer": "Create responsive, accessible user interfaces using modern frameworks. Optimize performance and ensure cross-browser compatibility.",
        "ML Engineer": "Deploy machine learning models to production, build ML pipelines, and optimize model performance. Work with data scientists and engineers."
    }
    
    for i in range(n):
        # Select seniority and appropriate title
        seniority = random.choice(SENIORITY_LEVELS)
        seniority_idx = SENIORITY_LEVELS.index(seniority)
        
        if seniority == "Entry":
            title = random.choice(JOB_TITLES["entry"])
        elif seniority == "Mid":
            title = random.choice(JOB_TITLES["mid"])
        elif seniority == "Senior":
            title = random.choice(JOB_TITLES["senior"])
        elif seniority == "Lead":
            title = random.choice(JOB_TITLES["lead"])
        elif seniority == "Principal":
            title = random.choice(JOB_TITLES["principal"])
        else:
            title = random.choice(JOB_TITLES["management"])
        
        # Build required skills based on role
        required_skills = []
        if "Data" in title or "ML" in title or "AI" in title:
            required_skills.extend(random.sample(SKILLS["programming"], 2))
            required_skills.extend(random.sample(SKILLS["ml_ai"], random.randint(3, 5)))
            required_skills.extend(random.sample(SKILLS["data"], 2))
        elif "DevOps" in title or "Cloud" in title:
            required_skills.extend(random.sample(SKILLS["programming"], 1))
            required_skills.extend(random.sample(SKILLS["cloud"], random.randint(3, 5)))
            required_skills.extend(random.sample(SKILLS["devops"], 2))
        elif "Frontend" in title:
            required_skills.extend(["JavaScript", "HTML5", "CSS3"])
            required_skills.extend(random.sample(SKILLS["frontend"], random.randint(3, 4)))
        elif "Backend" in title:
            required_skills.extend(random.sample(SKILLS["programming"], 2))
            required_skills.extend(random.sample(SKILLS["backend"], 2))
            required_skills.extend(random.sample(SKILLS["data"], 2))
        else:
            required_skills.extend(random.sample(SKILLS["programming"], 3))
            required_skills.extend(random.sample(SKILLS["frontend"] + SKILLS["backend"], 3))
        
        # Add soft skills for senior+ roles
        if seniority_idx >= 2:
            required_skills.extend(random.sample(SKILLS["soft_skills"], 2))
        
        # Remove duplicates
        required_skills = list(set(required_skills))
        
        # Generate description
        base_desc = job_descriptions.get(title.replace("Senior ", "").replace("Lead ", "").replace("Junior ", ""), 
                                        "Exciting opportunity to join our growing team.")
        description = f"{base_desc} "
        description += f"We're looking for a talented {title} to join our {random.choice(INDUSTRIES)} team. "
        description += f"You'll work with cutting-edge technologies including {', '.join(required_skills[:3])}. "
        
        if seniority_idx >= 2:
            description += "Leadership and mentoring opportunities available. "
        
        # Location
        city, country, lat, lon = random.choice(CITIES)
        
        # Company and industry
        company = random.choice(COMPANIES)
        industry = random.choice(INDUSTRIES)
        
        # Dates
        posted_days_ago = random.randint(0, 60)
        posted_at = base_date - timedelta(days=posted_days_ago)
        expires_at = posted_at + timedelta(days=random.randint(30, 90))
        
        # Salary based on seniority
        salary_ranges = {
            "Entry": (60, 90, 90, 120),
            "Mid": (90, 120, 120, 160),
            "Senior": (130, 160, 180, 220),
            "Lead": (160, 200, 220, 280),
            "Principal": (200, 250, 280, 350),
            "Director": (250, 300, 350, 500)
        }
        
        if random.random() > 0.2:  # 80% have salary
            sal_min_low, sal_min_high, sal_max_low, sal_max_high = salary_ranges[seniority]
            salary_min = random.randint(sal_min_low, sal_min_high) * 1000
            salary_max = random.randint(sal_max_low, sal_max_high) * 1000
            
            # Adjust for location
            if city in ["San Francisco", "New York"]:
                salary_min = int(salary_min * 1.3)
                salary_max = int(salary_max * 1.3)
        else:
            salary_min = None
            salary_max = None
        
        # Remote work
        remote = random.choice([True, False, True])  # 66% remote-friendly
        
        # Benefits
        benefits = random.sample([
            "Health Insurance", "401k Matching", "Stock Options", "Unlimited PTO",
            "Remote Work", "Learning Budget", "Gym Membership", "Flexible Hours"
        ], random.randint(3, 6))
        
        job = {
            "job_id": f"J{i:04d}",
            "title": title,
            "description": description,
            "required_skills": required_skills,
            "preferred_skills": random.sample(required_skills, min(3, len(required_skills))),
            "company": company,
            "industry": industry,
            "location": {"city": city, "country": country, "lat": lat, "lon": lon},
            "seniority": seniority,
            "employment_type": random.choice(["Full-time", "Full-time", "Full-time", "Contract"]),
            "posted_at": posted_at.isoformat(),
            "expires_at": expires_at.isoformat(),
            "salary_min": salary_min,
            "salary_max": salary_max,
            "remote": remote,
            "benefits": benefits,
            "company_reputation": random.uniform(0.6, 1.0),
            "urgency_score": random.uniform(0, 1),
            "applicants_count": random.randint(0, 200),
            "views_count": random.randint(50, 1000)
        }
        jobs.append(job)
    
    return jobs

def generate_interactions(members, jobs, n=500):
    """Generate synthetic member-job interactions."""
    interactions = []
    base_date = datetime.now()
    
    for _ in range(n):
        member = random.choice(members)
        job = random.choice(jobs)
        days_ago = random.randint(0, 30)
        timestamp = base_date - timedelta(days=days_ago)
        
        interaction = {
            "member_id": member["member_id"],
            "job_id": job["job_id"],
            "timestamp": timestamp.isoformat(),
            "action": random.choice(["view", "view", "view", "click", "click", "save", "apply"]),
            "device": random.choice(["desktop", "mobile", "tablet"]),
            "slot": random.choice(["homepage", "email", "search", "recommendations"])
        }
        interactions.append(interaction)
    
    return interactions

def main():
    """Generate and save all synthetic data."""
    print("Generating synthetic data...")
    
    members = generate_members(100)
    jobs = generate_jobs(200)
    interactions = generate_interactions(members, jobs, 500)
    
    # Save to JSON files
    with open("mini proj/members.json", "w") as f:
        json.dump(members, f, indent=2)
    
    with open("mini proj/jobs.json", "w") as f:
        json.dump(jobs, f, indent=2)
    
    with open("mini proj/interactions.json", "w") as f:
        json.dump(interactions, f, indent=2)
    
    print(f"Generated {len(members)} members, {len(jobs)} jobs, {len(interactions)} interactions")
    print("Data saved to members.json, jobs.json, interactions.json")

if __name__ == "__main__":
    main()


def main():
    """Generate and save all synthetic data."""
    print("Generating synthetic data...")
    
    members = generate_members(100)
    jobs = generate_jobs(200)
    interactions = generate_interactions(members, jobs, 500)
    
    # Save to JSON files
    with open("members.json", "w") as f:
        json.dump(members, f, indent=2)
    
    with open("jobs.json", "w") as f:
        json.dump(jobs, f, indent=2)
    
    with open("interactions.json", "w") as f:
        json.dump(interactions, f, indent=2)
    
    print(f"Generated {len(members)} members, {len(jobs)} jobs, {len(interactions)} interactions")
    print("Data saved to members.json, jobs.json, interactions.json")

if __name__ == "__main__":
    main()
