from pathlib import Path
import json
import warnings
from typing import Iterable

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / 'output'
CLUSTER_DIR = OUTPUT_DIR / 'clustering'
STAGE4_DIR = OUTPUT_DIR / 'stage4'
STAGE5_DIR = OUTPUT_DIR / 'stage5'
STAGE5_DIR.mkdir(parents=True, exist_ok=True)

LEARNER_CLUSTERS_PATH = CLUSTER_DIR / 'learner_profiles_with_clusters.csv'
COURSES_PATH = OUTPUT_DIR / 'data_processed' / 'courses_cleaned.csv'
TRANSACTIONS_PATH = OUTPUT_DIR / 'data_processed' / 'transactions_cleaned.csv'
STAGE4_CANDIDATES_PATH = STAGE4_DIR / 'recommendation_candidates.csv'
CLUSTER_PERSONAS_PATH = STAGE4_DIR / 'cluster_personas.csv'
CLUSTER_COURSE_ANALYSIS_PATH = STAGE4_DIR / 'cluster_course_analysis.csv'


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    learner_profiles = pd.read_csv(LEARNER_CLUSTERS_PATH)
    courses = pd.read_csv(COURSES_PATH)
    transactions = pd.read_csv(TRANSACTIONS_PATH)
    candidates = pd.read_csv(STAGE4_CANDIDATES_PATH)
    personas = pd.read_csv(CLUSTER_PERSONAS_PATH)
    cluster_course_analysis = pd.read_csv(CLUSTER_COURSE_ANALYSIS_PATH)
    transactions['TransactionDate'] = pd.to_datetime(transactions['TransactionDate'])
    return learner_profiles, courses, transactions, candidates, personas, cluster_course_analysis, courses.copy()


def compute_cluster_behavior_metrics(learner_profiles: pd.DataFrame, courses: pd.DataFrame, transactions: pd.DataFrame) -> tuple[dict, dict, dict, dict, dict]:
    tx_with_cluster = transactions.merge(learner_profiles[['UserID', 'Cluster']], on='UserID', how='left')
    tx_with_cluster = tx_with_cluster.merge(
        courses[['CourseID', 'CourseCategory', 'CourseLevel', 'CourseType']], on='CourseID', how='left'
    )

    cluster_course_counts = (
        tx_with_cluster.groupby(['Cluster', 'CourseID']).size().reset_index(name='cluster_course_count')
    )
    cluster_category_counts = (
        tx_with_cluster.groupby(['Cluster', 'CourseCategory']).size().reset_index(name='cluster_category_count')
    )
    cluster_level_counts = (
        tx_with_cluster.groupby(['Cluster', 'CourseLevel']).size().reset_index(name='cluster_level_count')
    )
    cluster_type_counts = (
        tx_with_cluster.groupby(['Cluster', 'CourseType']).size().reset_index(name='cluster_type_count')
    )

    cluster_course_max = cluster_course_counts.groupby('Cluster')['cluster_course_count'].max().to_dict()
    cluster_category_max = cluster_category_counts.groupby('Cluster')['cluster_category_count'].max().to_dict()
    cluster_level_max = cluster_level_counts.groupby('Cluster')['cluster_level_count'].max().to_dict()
    cluster_type_max = cluster_type_counts.groupby('Cluster')['cluster_type_count'].max().to_dict()

    cluster_course_lookup = {
        (int(row['Cluster']), int(row['CourseID'].split('CR')[-1]) if isinstance(row['CourseID'], str) and row['CourseID'].startswith('CR') else row['CourseID']): row['cluster_course_count']
        for _, row in cluster_course_counts.iterrows()
    }
    cluster_category_lookup = {
        (int(row['Cluster']), row['CourseCategory']): row['cluster_category_count']
        for _, row in cluster_category_counts.iterrows()
    }
    cluster_level_lookup = {
        (int(row['Cluster']), row['CourseLevel']): row['cluster_level_count']
        for _, row in cluster_level_counts.iterrows()
    }
    cluster_type_lookup = {
        (int(row['Cluster']), row['CourseType']): row['cluster_type_count']
        for _, row in cluster_type_counts.iterrows()
    }

    return (
        cluster_course_lookup,
        cluster_category_lookup,
        cluster_level_lookup,
        cluster_type_lookup,
        {
            'course_max': cluster_course_max,
            'category_max': cluster_category_max,
            'level_max': cluster_level_max,
            'type_max': cluster_type_max,
        },
    )


def normalize_rating(rating: float, min_rating: float, max_rating: float) -> float:
    if max_rating <= min_rating:
        return 0.0
    return float((rating - min_rating) / (max_rating - min_rating))


def build_score_components(candidates: pd.DataFrame, learner_profiles: pd.DataFrame, courses: pd.DataFrame, cluster_metrics: dict) -> pd.DataFrame:
    courses = courses.copy()
    candidates = candidates.copy()
    learner_profiles = learner_profiles.copy()

    course_rating_min = float(courses['CourseRating'].min())
    course_rating_max = float(courses['CourseRating'].max())

    cluster_course_lookup = cluster_metrics['course_lookup']
    cluster_category_lookup = cluster_metrics['category_lookup']
    cluster_level_lookup = cluster_metrics['level_lookup']
    cluster_type_lookup = cluster_metrics['type_lookup']
    maxima = cluster_metrics['maxima']

    score_rows = []
    for _, row in candidates.iterrows():
        cluster_id = int(row['Cluster'])
        course_id = row['CourseID']
        pref_category = row['PreferredCategory']
        pref_level = row['PreferredLevel']
        pref_type = row['PreferredType']
        course_category = row['CourseCategory']
        course_level = row['CourseLevel']
        course_type = row['CourseType']
        rating = float(row['CourseRating'])

        course_key = course_id if not isinstance(course_id, str) or not course_id.startswith('CR') else course_id
        cluster_course_count = cluster_course_lookup.get((cluster_id, course_key), 0)
        cluster_category_count = cluster_category_lookup.get((cluster_id, course_category), 0)
        cluster_level_count = cluster_level_lookup.get((cluster_id, course_level), 0)
        cluster_type_count = cluster_type_lookup.get((cluster_id, course_type), 0)

        max_course_count = float(maxima['course_max'].get(cluster_id, 0))
        max_category_count = float(maxima['category_max'].get(cluster_id, 0))
        max_level_count = float(maxima['level_max'].get(cluster_id, 0))
        max_type_count = float(maxima['type_max'].get(cluster_id, 0))

        cluster_relevance = 0.0 if max_course_count == 0 else cluster_course_count / max_course_count
        category_match = 1.0 if course_category == pref_category else (0.0 if max_category_count == 0 else 0.5 * (cluster_category_count / max_category_count))
        level_match = 1.0 if course_level == pref_level else (0.0 if max_level_count == 0 else 0.5 * (cluster_level_count / max_level_count))
        course_rating_norm = normalize_rating(rating, course_rating_min, course_rating_max)
        cluster_popularity = 0.0 if max_category_count == 0 else cluster_category_count / max_category_count
        course_type_match = 1.0 if course_type == pref_type else (0.0 if max_type_count == 0 else 0.5 * (cluster_type_count / max_type_count))

        score = (
            0.30 * cluster_relevance
            + 0.25 * category_match
            + 0.20 * level_match
            + 0.15 * course_rating_norm
            + 0.05 * cluster_popularity
            + 0.05 * course_type_match
        )

        row_dict = row.to_dict()
        row_dict.update({
            'ClusterRelevance': round(float(cluster_relevance), 6),
            'CategoryMatch': round(float(category_match), 6),
            'LevelMatch': round(float(level_match), 6),
            'CourseRatingNormalized': round(float(course_rating_norm), 6),
            'ClusterPopularity': round(float(cluster_popularity), 6),
            'CourseTypeMatch': round(float(course_type_match), 6),
            'RecommendationScore': round(float(score), 6),
        })
        score_rows.append(row_dict)

    scored_candidates = pd.DataFrame(score_rows)
    return scored_candidates


def build_reasons(row: dict) -> str:
    reasons = []
    if row['CategoryMatch'] >= 0.999:
        reasons.append('Matches your preferred category')
    elif row['CategoryMatch'] >= 0.5:
        reasons.append('Strong category fit')
    if row['LevelMatch'] >= 0.999:
        reasons.append('Matches your preferred learning level')
    elif row['LevelMatch'] >= 0.4:
        reasons.append('Reasonable level fit')
    if row['CourseRatingNormalized'] >= 0.75:
        reasons.append('Highly rated course')
    elif row['CourseRatingNormalized'] >= 0.5:
        reasons.append('Solid course rating')
    if row['ClusterRelevance'] >= 0.6 or row['ClusterPopularity'] >= 0.6:
        reasons.append('Popular among learners in your segment')
    if row['CourseTypeMatch'] >= 0.999:
        reasons.append('Matches your preferred course type')
    elif row['CourseTypeMatch'] >= 0.4:
        reasons.append('Compatible with your preferred course type')
    if row['RecommendationScore'] >= 0.7:
        reasons.append('Strong overall relevance')
    if not reasons:
        return 'Relevant candidate for your profile'
    return '; '.join(reasons[:4])


def apply_diversity(candidates: pd.DataFrame, top_n: int = 5, diversity_margin: float = 0.03) -> pd.DataFrame:
    if candidates.empty:
        return candidates
    selected = []
    selected_categories = set()
    selected_ids = set()
    sorted_candidates = candidates.sort_values(
        by=['RecommendationScore', 'CourseRating', 'CourseName'],
        ascending=[False, False, True],
        kind='mergesort',
    )
    for _, row in sorted_candidates.iterrows():
        if len(selected) >= top_n:
            break
        if row['CourseCategory'] in selected_categories:
            alternate = None
            for _, alt in sorted_candidates.iterrows():
                if alt['CourseID'] in selected_ids:
                    continue
                if alt['CourseCategory'] not in selected_categories:
                    alternate = alt
                    break
            if alternate is not None and alternate['RecommendationScore'] >= row['RecommendationScore'] - diversity_margin:
                continue
        selected.append(row.to_dict())
        selected_categories.add(row['CourseCategory'])
        selected_ids.add(row['CourseID'])
    return pd.DataFrame(selected)


def create_ranked_recommendations(scored_candidates: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    ranked_rows = []
    for user_id, user_frame in scored_candidates.groupby('UserID', sort=True):
        user_frame = user_frame.copy()
        user_frame = user_frame.sort_values(
            by=['RecommendationScore', 'CourseRating', 'CourseName'],
            ascending=[False, False, True],
            kind='mergesort',
        ).reset_index(drop=True)
        diversified = apply_diversity(user_frame, top_n=top_n)
        if diversified.empty:
            continue
        diversified = diversified.reset_index(drop=True)
        diversified['Rank'] = range(1, len(diversified) + 1)
        diversified['TopN'] = top_n
        diversified['Explanation'] = diversified.apply(build_reasons, axis=1)
        for _, rec in diversified.iterrows():
            ranked_rows.append(rec.to_dict())
    return pd.DataFrame(ranked_rows)


def build_validation(scored_candidates: pd.DataFrame, top5_recommendations: pd.DataFrame, top10_recommendations: pd.DataFrame, learner_profiles: pd.DataFrame, transactions: pd.DataFrame, courses: pd.DataFrame) -> dict:
    learners = set(learner_profiles['UserID'])
    top5_learners = set(top5_recommendations['UserID'])
    top10_learners = set(top10_recommendations['UserID'])
    validation = {
        'learners_with_top5': int(len(top5_learners)),
        'learners_with_top10': int(len(top10_learners)),
        'learners_without_top5': int(len(learners - top5_learners)),
        'learners_without_top10': int(len(learners - top10_learners)),
        'already_enrolled_excluded': bool(
            scored_candidates.merge(transactions[['UserID', 'CourseID']], on=['UserID', 'CourseID'], how='inner').empty
        ),
        'duplicate_recommendations': int(
            top10_recommendations.duplicated(subset=['UserID', 'CourseID']).sum()
        ),
        'score_range_ok': bool((top10_recommendations['RecommendationScore'].between(0, 1)).all()),
        'ranks_ordered': bool(
            top10_recommendations.groupby('UserID')['Rank'].apply(lambda s: s.is_monotonic_increasing).all()
        ),
        'missing_course_metadata': int(
            top10_recommendations[['CourseName', 'CourseCategory', 'CourseLevel', 'CourseType', 'CourseRating']].isna().sum().sum()
        ),
        'missing_reasons': int(top10_recommendations['Explanation'].isna().sum()),
        'recommendations_in_courses_dataset': bool(
            top10_recommendations['CourseID'].isin(courses['CourseID']).all()
        ),
    }
    return validation


def build_metrics(scored_candidates: pd.DataFrame, top5_recommendations: pd.DataFrame, top10_recommendations: pd.DataFrame, learner_profiles: pd.DataFrame, courses: pd.DataFrame, personas: pd.DataFrame) -> dict:
    total_learners = len(learner_profiles)
    metrics = {
        'proxy_metrics': {
            'coverage_top5': round(float(len(set(top5_recommendations['UserID'])) / total_learners), 4),
            'coverage_top10': round(float(len(set(top10_recommendations['UserID'])) / total_learners), 4),
            'eligible_candidates_per_learner': round(float(len(scored_candidates) / total_learners), 2),
            'average_recommendation_score_top5': round(float(top5_recommendations['RecommendationScore'].mean()), 4),
            'average_recommendation_score_top10': round(float(top10_recommendations['RecommendationScore'].mean()), 4),
            'category_diversity_top5': round(float(top5_recommendations['CourseCategory'].nunique() / max(1, len(top5_recommendations['CourseCategory'].dropna().unique()))), 4),
            'category_diversity_top10': round(float(top10_recommendations['CourseCategory'].nunique() / max(1, len(top10_recommendations['CourseCategory'].dropna().unique()))), 4),
            'preferred_category_match_rate_top5': round(float((top5_recommendations['CourseCategory'] == top5_recommendations['PreferredCategory']).mean()), 4),
            'preferred_level_match_rate_top5': round(float((top5_recommendations['CourseLevel'] == top5_recommendations['PreferredLevel']).mean()), 4),
            'preferred_type_match_rate_top5': round(float((top5_recommendations['CourseType'] == top5_recommendations['PreferredType']).mean()), 4),
            'average_recommended_rating_top5': round(float(top5_recommendations['CourseRating'].mean()), 4),
            'average_recommended_rating_top10': round(float(top10_recommendations['CourseRating'].mean()), 4),
        },
        'example_recommendations': [],
    }

    cluster_to_persona = {
        int(row['ClusterID']): row['PersonaName'] for _, row in personas.iterrows()
    }
    for cluster_id in sorted(learner_profiles['Cluster'].astype(int).unique()):
        cluster_users = learner_profiles[learner_profiles['Cluster'] == cluster_id]['UserID'].tolist()
        if not cluster_users:
            continue
        sample_user = cluster_users[0]
        user_top5 = top5_recommendations[top5_recommendations['UserID'] == sample_user].copy()
        if user_top5.empty:
            continue
        metrics['example_recommendations'].append({
            'UserID': sample_user,
            'Cluster': int(cluster_id),
            'LearnerPersona': cluster_to_persona.get(int(cluster_id), 'Unknown'),
            'Top5Courses': user_top5[['CourseName', 'RecommendationScore', 'Rank', 'Explanation']].to_dict(orient='records'),
        })
    return metrics


def write_outputs(scored_candidates: pd.DataFrame, top5_recommendations: pd.DataFrame, top10_recommendations: pd.DataFrame, explanations: pd.DataFrame, validation: dict, metrics: dict) -> None:
    scored_candidates.to_csv(STAGE5_DIR / 'recommendation_scores.csv', index=False)
    top5_recommendations.to_csv(STAGE5_DIR / 'top_5_recommendations.csv', index=False)
    top10_recommendations.to_csv(STAGE5_DIR / 'top_10_recommendations.csv', index=False)
    explanations.to_csv(STAGE5_DIR / 'recommendation_explanations.csv', index=False)
    with open(STAGE5_DIR / 'recommendation_validation.json', 'w', encoding='utf-8') as fh:
        json.dump(validation, fh, indent=2)
    with open(STAGE5_DIR / 'recommendation_metrics.json', 'w', encoding='utf-8') as fh:
        json.dump(metrics, fh, indent=2)

    scoring_doc = {
        'scoring_strategy': 'Explainable weighted score using cluster relevance, category match, level match, course rating, cluster popularity, and course type match.',
        'formula': 'Score = 0.30*ClusterRelevance + 0.25*CategoryMatch + 0.20*LevelMatch + 0.15*CourseRatingNormalized + 0.05*ClusterPopularity + 0.05*CourseTypeMatch',
        'component_scaling': {
            'ClusterRelevance': '0-1 from normalized cluster-course frequency for the specific course',
            'CategoryMatch': '1.0 when course category equals learner preferred category; otherwise 0.5 * (cluster category frequency / max cluster category frequency)',
            'LevelMatch': '1.0 when course level equals learner preferred level; otherwise 0.5 * (cluster level frequency / max cluster level frequency)',
            'CourseRatingNormalized': 'Normalized to 0-1 using actual minimum and maximum course ratings in the Courses dataset',
            'ClusterPopularity': '0-1 from normalized cluster category frequency for the course category',
            'CourseTypeMatch': '1.0 when course type equals learner preferred type; otherwise 0.5 * (cluster type frequency / max cluster type frequency)',
        },
        'weights': {
            'ClusterRelevance': 0.30,
            'CategoryMatch': 0.25,
            'LevelMatch': 0.20,
            'CourseRatingNormalized': 0.15,
            'ClusterPopularity': 0.05,
            'CourseTypeMatch': 0.05,
        },
        'notes': 'Top-N recommendations are selected after scoring and then diversified to reduce duplicate-category recommendations while preserving relevance.',
    }
    with open(STAGE5_DIR / 'recommendation_scoring_document.json', 'w', encoding='utf-8') as fh:
        json.dump(scoring_doc, fh, indent=2)

    with open(STAGE4_DIR / 'recommendation_scoring_document.json', 'w', encoding='utf-8') as fh:
        json.dump(scoring_doc, fh, indent=2)


def main() -> None:
    learner_profiles, courses, transactions, candidates, personas, cluster_course_analysis, _ = load_inputs()
    cluster_metrics = compute_cluster_behavior_metrics(learner_profiles, courses, transactions)
    scored_candidates = build_score_components(candidates, learner_profiles, courses, {
        'course_lookup': cluster_metrics[0],
        'category_lookup': cluster_metrics[1],
        'level_lookup': cluster_metrics[2],
        'type_lookup': cluster_metrics[3],
        'maxima': cluster_metrics[4],
    })

    top5 = create_ranked_recommendations(scored_candidates, top_n=5)
    top10 = create_ranked_recommendations(scored_candidates, top_n=10)
    explanations = top10[['UserID', 'CourseID', 'CourseName', 'Explanation', 'RecommendationScore', 'Rank']].copy()

    validation = build_validation(scored_candidates, top5, top10, learner_profiles, transactions, courses)
    metrics = build_metrics(scored_candidates, top5, top10, learner_profiles, courses, personas)
    write_outputs(scored_candidates, top5, top10, explanations, validation, metrics)

    print('Stage 5 completed successfully.')
    print('Outputs written to', STAGE5_DIR)
    print('Top 5 learners:', len(set(top5['UserID'])))
    print('Top 10 learners:', len(set(top10['UserID'])))


if __name__ == '__main__':
    main()
