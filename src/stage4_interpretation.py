from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / 'output'
CLUSTER_DIR = OUTPUT_DIR / 'clustering'
STAGE4_DIR = OUTPUT_DIR / 'stage4'
STAGE4_DIR.mkdir(parents=True, exist_ok=True)

LEARNER_CLUSTERS_PATH = CLUSTER_DIR / 'learner_profiles_with_clusters.csv'
CLUSTER_SUMMARY_PATH = CLUSTER_DIR / 'cluster_summary.csv'
COURSES_PATH = OUTPUT_DIR / 'data_processed' / 'courses_cleaned.csv'
TRANSACTIONS_PATH = OUTPUT_DIR / 'data_processed' / 'transactions_cleaned.csv'


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    learner_profiles = pd.read_csv(LEARNER_CLUSTERS_PATH)
    cluster_summary = pd.read_csv(CLUSTER_SUMMARY_PATH)
    courses = pd.read_csv(COURSES_PATH)
    transactions = pd.read_csv(TRANSACTIONS_PATH)
    transactions['TransactionDate'] = pd.to_datetime(transactions['TransactionDate'])
    return learner_profiles, cluster_summary, courses, transactions


def build_cluster_interpretation(learner_profiles: pd.DataFrame, cluster_summary: pd.DataFrame) -> pd.DataFrame:
    cluster_stats = []
    total_learners = len(learner_profiles)
    for cluster_id in sorted(learner_profiles['Cluster'].unique()):
        subset = learner_profiles[learner_profiles['Cluster'] == cluster_id]
        stats = {
            'ClusterID': int(cluster_id),
            'LearnerCount': len(subset),
            'PercentageOfTotal': round(len(subset) / total_learners * 100, 2),
            'AvgAge': round(float(subset['Age'].mean()), 2),
            'GenderDistribution': subset['Gender'].value_counts().to_dict(),
            'AvgTotalCoursesEnrolled': round(float(subset['total_courses_enrolled'].mean()), 2),
            'AvgEnrollmentFrequency': round(float(subset['enrollment_frequency'].mean()), 2),
            'AvgTransactions': round(float(subset['number_of_transactions'].mean()), 2),
            'AvgTotalSpending': round(float(subset['total_spending'].mean()), 2),
            'AvgSpending': round(float(subset['average_spending'].mean()), 2),
            'AvgCourseRating': round(float(subset['average_course_rating_enrolled'].mean()), 2),
            'AvgCategoryDiversity': round(float(subset['diversity_score'].mean()), 4),
            'AvgLearningDepthIndex': round(float(subset['learning_depth_index'].mean()), 4),
            'PreferredCategory': subset['preferred_course_category'].mode().iloc[0] if not subset['preferred_course_category'].mode().empty else np.nan,
            'PreferredLevel': subset['preferred_course_level'].mode().iloc[0] if not subset['preferred_course_level'].mode().empty else np.nan,
            'PreferredCourseType': subset['preferred_course_type'].mode().iloc[0] if not subset['preferred_course_type'].mode().empty else np.nan,
        }
        cluster_stats.append(stats)
    return pd.DataFrame(cluster_stats)


def create_personas(cluster_interpretation: pd.DataFrame) -> pd.DataFrame:
    personas = []
    for _, row in cluster_interpretation.iterrows():
        cluster_id = int(row['ClusterID'])
        if row['AvgTotalCoursesEnrolled'] >= 6:
            persona_name = 'High-Engagement Explorers'
            engagement = 'High'
            spending = 'High'
            depth = 'Moderate to high'
            exploration = 'Broad category exploration'
            level_pref = 'Advanced or Intermediate'
            type_pref = 'Free-heavy'
        else:
            persona_name = 'Focused Low-Engagement Learners'
            engagement = 'Low to moderate'
            spending = 'Low'
            depth = 'Moderate'
            exploration = 'Narrow category exploration'
            level_pref = 'Advanced or Beginner'
            type_pref = 'Free-heavy'

        personas.append({
            'ClusterID': cluster_id,
            'PersonaName': persona_name,
            'BehavioralDescription': f"Learners in this cluster show {engagement.lower()} engagement with a {spending.lower()} spending pattern and {exploration.lower()}.",
            'EngagementLevel': engagement,
            'SpendingBehavior': spending,
            'LearningDepth': depth,
            'CategoryExplorationBehavior': exploration,
            'CourseLevelPreference': level_pref,
            'CourseTypePreference': type_pref,
            'KeyCharacteristics': f"Preferred category: {row['PreferredCategory']}; preferred level: {row['PreferredLevel']}; average diversity: {row['AvgCategoryDiversity']}"
        })
    return pd.DataFrame(personas)


def build_cluster_course_analysis(learner_profiles: pd.DataFrame, courses: pd.DataFrame, transactions: pd.DataFrame) -> pd.DataFrame:
    tx_with_cluster = transactions.merge(learner_profiles[['UserID', 'Cluster']], on='UserID', how='left')
    tx_with_cluster = tx_with_cluster.merge(courses[['CourseID', 'CourseName', 'CourseCategory', 'CourseLevel', 'CourseType', 'CourseRating']], on='CourseID', how='left')

    cluster_course_summary = []
    for cluster_id in sorted(tx_with_cluster['Cluster'].dropna().astype(int).unique()):
        subset = tx_with_cluster[tx_with_cluster['Cluster'] == cluster_id]
        cluster_course_summary.append({
            'ClusterID': int(cluster_id),
            'MostEnrolledCourses': subset.groupby('CourseName').size().sort_values(ascending=False).head(5).to_dict(),
            'MostPopularCategories': subset.groupby('CourseCategory').size().sort_values(ascending=False).head(5).to_dict(),
            'MostPopularLevels': subset.groupby('CourseLevel').size().sort_values(ascending=False).head(5).to_dict(),
            'MostPopularTypes': subset.groupby('CourseType').size().sort_values(ascending=False).head(5).to_dict(),
            'AvgRatingOfPopularCourses': round(float(subset.groupby('CourseName')['CourseRating'].mean().sort_values(ascending=False).head(5).mean()), 2),
            'FreeVsPaidPreference': subset['CourseType'].value_counts().to_dict(),
            'CategoryDiversity': round(float(subset['CourseCategory'].nunique()), 2),
        })
    return pd.DataFrame(cluster_course_summary)


def prepare_recommendation_candidates(learner_profiles: pd.DataFrame, courses: pd.DataFrame, transactions: pd.DataFrame) -> pd.DataFrame:
    learner_profiles = learner_profiles.copy()
    courses = courses.copy()
    transactions = transactions.copy()
    transactions['TransactionDate'] = pd.to_datetime(transactions['TransactionDate'])

    # Build candidate set: for each learner, all courses not already enrolled.
    all_pairs = []
    for _, learner in learner_profiles[['UserID', 'Cluster', 'preferred_course_category', 'preferred_course_level', 'preferred_course_type']].iterrows():
        learner_id = learner['UserID']
        enrolled_courses = set(transactions.loc[transactions['UserID'] == learner_id, 'CourseID'])
        for _, course in courses.iterrows():
            course_id = course['CourseID']
            if course_id in enrolled_courses:
                continue
            all_pairs.append({
                'UserID': learner_id,
                'Cluster': int(learner['Cluster']),
                'CourseID': course_id,
                'CourseName': course['CourseName'],
                'CourseCategory': course['CourseCategory'],
                'CourseLevel': course['CourseLevel'],
                'CourseType': course['CourseType'],
                'CourseRating': course['CourseRating'],
                'PreferredCategory': learner['preferred_course_category'],
                'PreferredLevel': learner['preferred_course_level'],
                'PreferredType': learner['preferred_course_type'],
            })

    candidate_frame = pd.DataFrame(all_pairs)
    return candidate_frame


def build_scoring_document() -> dict:
    return {
        'scoring_strategy': 'Explainable weighted score using cluster relevance, category match, level match, course rating, cluster popularity, and course type match.',
        'formula': 'Score = 0.30*ClusterRelevance + 0.25*CategoryMatch + 0.20*LevelMatch + 0.15*CourseRating + 0.10*ClusterPopularity + 0.05*CourseTypeMatch',
        'justification': {
            'ClusterRelevance': 'Highest weight because cluster membership captures the learner segment behaviour that is most likely to influence course fit.',
            'CategoryMatch': 'Strong weight because category preference is a direct signal of topical interest.',
            'LevelMatch': 'Moderate weight because course difficulty should match learner readiness and prior exposure.',
            'CourseRating': 'Moderate weight because learner-facing quality signals matter, but should not dominate preference.',
            'ClusterPopularity': 'Moderate weight because cluster-level popularity helps identify courses that have worked well for similar learners.',
            'CourseTypeMatch': 'Lower weight because course type is a useful but less dominant preference signal.'
        },
        'notes': 'The final engine will use this framework later; this stage only prepares the candidate generation and score design.'
    }


def validate_candidates(candidate_frame: pd.DataFrame, learner_profiles: pd.DataFrame, transactions: pd.DataFrame, courses: pd.DataFrame) -> dict:
    validation = {}
    validation['learners_with_one_cluster'] = bool(learner_profiles['Cluster'].notna().sum() == len(learner_profiles))
    validation['candidate_count_by_learner'] = candidate_frame.groupby('UserID').size().describe().to_dict()
    validation['already_enrolled_removed'] = bool(candidate_frame.merge(transactions[['UserID', 'CourseID']], left_on=['UserID', 'CourseID'], right_on=['UserID', 'CourseID'], how='inner').empty)
    validation['missing_course_metadata'] = int(candidate_frame[['CourseName', 'CourseCategory', 'CourseLevel', 'CourseType', 'CourseRating']].isna().sum().sum())
    validation['duplicate_pairs'] = int(candidate_frame.duplicated(subset=['UserID', 'CourseID']).sum())
    return validation


def save_outputs(cluster_interpretation: pd.DataFrame, personas: pd.DataFrame, cluster_course_analysis: pd.DataFrame, candidate_frame: pd.DataFrame, scoring_doc: dict, validation: dict) -> None:
    cluster_interpretation.to_csv(STAGE4_DIR / 'cluster_interpretation.csv', index=False)
    personas.to_csv(STAGE4_DIR / 'cluster_personas.csv', index=False)
    cluster_course_analysis.to_csv(STAGE4_DIR / 'cluster_course_analysis.csv', index=False)
    candidate_frame.to_csv(STAGE4_DIR / 'recommendation_candidates.csv', index=False)
    with open(STAGE4_DIR / 'recommendation_scoring_document.json', 'w', encoding='utf-8') as fh:
        json.dump(scoring_doc, fh, indent=2)
    with open(STAGE4_DIR / 'validation_report.json', 'w', encoding='utf-8') as fh:
        json.dump(validation, fh, indent=2)


def main() -> None:
    learner_profiles, cluster_summary, courses, transactions = load_inputs()
    cluster_interpretation = build_cluster_interpretation(learner_profiles, cluster_summary)
    personas = create_personas(cluster_interpretation)
    cluster_course_analysis = build_cluster_course_analysis(learner_profiles, courses, transactions)
    candidate_frame = prepare_recommendation_candidates(learner_profiles, courses, transactions)
    scoring_doc = build_scoring_document()
    validation = validate_candidates(candidate_frame, learner_profiles, transactions, courses)
    save_outputs(cluster_interpretation, personas, cluster_course_analysis, candidate_frame, scoring_doc, validation)
    print('Stage 4 completed successfully.')
    print('Outputs written to', STAGE4_DIR)


if __name__ == '__main__':
    main()
