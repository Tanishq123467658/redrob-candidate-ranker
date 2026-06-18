import sys
sys.path.insert(0, '.')

# Test Stage 1
from src.stage1_jd_parser import parse_jd, get_retrieval_query
jd = parse_jd(output_path=None)
req = len(jd["required_skills"])
dis = len(jd["hard_disqualifiers"])
query = get_retrieval_query(jd)[:80]
print(f"Stage 1 OK: {req} required skills, {dis} disqualifiers")
print(f"  Query: {query}...")

# Test config
from src.config import SCORING_WEIGHTS, PENALTIES, REWARDS
w_sum = sum(SCORING_WEIGHTS.values())
print(f"Config OK: weights sum = {w_sum:.2f}")

# Test utils
from src.utils import normalize_text, days_since, proficiency_weight
n = normalize_text("FAISS + Pinecone")
d = days_since("2026-01-01")
p = proficiency_weight("advanced")
print(f"Utils OK: normalize={n}, days={d}, prof={p}")

# Test data loader
from src.data_loader import load_all_candidates
candidates = load_all_candidates(
    r"[PUB] India_runs_data_and_ai_challenge\India_runs_data_and_ai_challenge\sample_candidates.json",
    max_candidates=5
)
print(f"Data loader OK: loaded {len(candidates)} candidates")

# Test Stage 3 features on first candidate
c = candidates[0]
from src.stage3_features.profile_features import extract_profile_features
from src.stage3_features.career_features import extract_career_features
from src.stage3_features.behavioral_features import extract_behavioral_features
from src.stage3_features.derived_features import extract_derived_features
from src.stage3_features.honeypot_detector import detect_honeypot

pf = extract_profile_features(c)
cf = extract_career_features(c)
bf = extract_behavioral_features(c)
df = extract_derived_features(c)
is_hp, conf, reasons = detect_honeypot(c)

print(f"Profile features OK: skill_match={pf['skill_match_score']:.3f}, edu={pf['education_score']:.3f}")
print(f"Career features OK: consulting_ratio={cf['consulting_ratio']:.3f}, ml_months={cf['production_ml_months']}")
print(f"Behavioral features OK: aggregate={bf['behavioral_aggregate_score']:.3f}")
print(f"Derived features OK: retrieval={df['retrieval_systems_expertise_score']:.3f}, embeddings={df['embeddings_and_vectors_score']:.3f}")
print(f"Honeypot detection OK: is_hp={is_hp}, confidence={conf:.2f}")

print()
print("All smoke tests PASSED!")
