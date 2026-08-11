from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / 'output' / 'data_processed'
OUTPUT_DIR = ROOT / 'output'
FEATURE_DIR = OUTPUT_DIR / 'features'
FEATURE_DIR.mkdir(parents=True, exist_ok=True)

USERS_PATH = DATA_DIR / 'users_cleaned.csv'
COURSES_PATH = DATA_DIR / 'courses_cleaned.csv'
TRANSACTIONS_PATH = DATA_DIR / 'transactions_cleaned.csv'


def load_stage1_outputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    users = pd.read_csv(USERS_PATH)
    courses = pd.read_csv(COURSES_PATH)
    transactions = pd.read_csv(TRANSACTIONS_PATH)
    transactions['TransactionDate'] = pd.to_datetime(transactions['TransactionDate'])
    return users, courses, transactions


def build_learner_profiles(users: pd.DataFrame, courses: pd.DataFrame, transactions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    # Base learner table: one row per UserID
    learner_profiles = users[['UserID', 'Age', 'Gender']].copy()

    # Aggregate transactions to user level
    tx_user = transactions.groupby('UserID').agg(
        total_courses_enrolled=('CourseID', 'nunique'),
        enrollment_frequency=('TransactionDate', 'nunique'),
        number_of_transactions=('TransactionID', 'count'),
        unique_courses_enrolled=('CourseID', 'nunique'),
        total_spending=('Amount', 'sum'),
        average_spending=('Amount', 'mean'),
        median_spending=('Amount', 'median'),
        spending_variability=('Amount', 'std'),
    ).reset_index()

    # Merge with learners and fill zeros for users without transactions
    learner_profiles = learner_profiles.merge(tx_user, on='UserID', how='left')
    learner_profiles[['total_courses_enrolled', 'enrollment_frequency', 'number_of_transactions', 'unique_courses_enrolled']] = learner_profiles[
        ['total_courses_enrolled', 'enrollment_frequency', 'number_of_transactions', 'unique_courses_enrolled']
    ].fillna(0)
    learner_profiles[['total_spending', 'average_spending', 'median_spending', 'spending_variability']] = learner_profiles[
        ['total_spending', 'average_spending', 'median_spending', 'spending_variability']
    ].fillna(0)

    # Merge course metadata to transactions
    tx_with_meta = transactions.merge(courses[['CourseID', 'CourseCategory', 'CourseLevel', 'CourseType', 'CourseRating']], on='CourseID', how='left')

    # Preference features
    user_preferences = tx_with_meta.groupby('UserID').agg(
        preferred_course_category=('CourseCategory', lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan),
        preferred_course_level=('CourseLevel', lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan),
        preferred_course_type=('CourseType', lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan),
        average_course_rating_enrolled=('CourseRating', 'mean'),
    ).reset_index()

    learner_profiles = learner_profiles.merge(user_preferences, on='UserID', how='left')
    learner_profiles['average_course_rating_enrolled'] = learner_profiles['average_course_rating_enrolled'].fillna(np.nan)

    # Learning diversity features
    category_exploration = tx_with_meta.groupby('UserID')['CourseCategory'].nunique().reset_index(name='num_unique_categories_explored')
    learner_profiles = learner_profiles.merge(category_exploration, on='UserID', how='left')
    learner_profiles['num_unique_categories_explored'] = learner_profiles['num_unique_categories_explored'].fillna(0)

    total_categories = courses['CourseCategory'].nunique()
    learner_profiles['diversity_score'] = learner_profiles['num_unique_categories_explored'] / total_categories

    # Learning depth index
    # Definition: weighted proportion of enrolled course levels using Beginner=1, Intermediate=2, Advanced=3.
    # Formula: sum(level_weight * count) / (max_weight * total_enrollments)
    level_weights = {'Beginner': 1, 'Intermediate': 2, 'Advanced': 3}
    level_counts = tx_with_meta.groupby(['UserID', 'CourseLevel']).size().unstack(fill_value=0)
    for level in ['Beginner', 'Intermediate', 'Advanced']:
        if level not in level_counts.columns:
            level_counts[level] = 0
    level_counts = level_counts[['Beginner', 'Intermediate', 'Advanced']]

    level_counts['learning_depth_index'] = (
        level_counts['Beginner'] * 1 + level_counts['Intermediate'] * 2 + level_counts['Advanced'] * 3
    ) / (3 * level_counts.sum(axis=1).replace(0, np.nan))
    level_counts = level_counts[['learning_depth_index']].reset_index()

    learner_profiles = learner_profiles.merge(level_counts, on='UserID', how='left')
    learner_profiles['learning_depth_index'] = learner_profiles['learning_depth_index'].fillna(0.0)

    # Keep human-readable profile table ordered by UserID
    learner_profiles = learner_profiles.sort_values('UserID').reset_index(drop=True)

    # Clustering-ready feature set: numeric features only, plus encoded categoricals for interpretation
    clustering_df = learner_profiles[['Age', 'total_courses_enrolled', 'enrollment_frequency', 'number_of_transactions',
                                     'unique_courses_enrolled', 'average_course_rating_enrolled', 'total_spending',
                                     'average_spending', 'median_spending', 'spending_variability',
                                     'num_unique_categories_explored', 'diversity_score', 'learning_depth_index']].copy()

    # Fill numeric gaps for zero-transaction users
    clustering_df = clustering_df.fillna(0)

    # Create a categorical encoding table for the human-readable profile while keeping original columns intact
    categorical_cols = ['Gender', 'preferred_course_category', 'preferred_course_level', 'preferred_course_type']
    categorical_frame = learner_profiles[categorical_cols].copy()
    categorical_frame = categorical_frame.fillna('Unknown')

    encoded_df = pd.get_dummies(categorical_frame, columns=categorical_cols, prefix_sep='=')
    clustering_ready = pd.concat([clustering_df, encoded_df], axis=1)
    clustering_ready.insert(0, 'UserID', learner_profiles['UserID'])

    feature_dictionary = {
        'Age': 'User age in years from the Users sheet.',
        'Gender': 'User gender from the Users sheet.',
        'total_courses_enrolled': 'Count of unique courses associated with the learner via transactions.',
        'enrollment_frequency': 'Number of distinct transaction dates for the learner; reflects how often the learner engages over time.',
        'number_of_transactions': 'Total number of transaction rows for the learner.',
        'unique_courses_enrolled': 'Count of unique courses the learner appears in transactions for.',
        'preferred_course_category': 'Most common course category in the learner\'s transaction history.',
        'preferred_course_level': 'Most common course level in the learner\'s transaction history.',
        'preferred_course_type': 'Most common course type in the learner\'s transaction history.',
        'average_course_rating_enrolled': 'Mean CourseRating of the learner\'s enrolled courses.',
        'total_spending': 'Sum of transaction amounts for the learner.',
        'average_spending': 'Mean transaction amount for the learner.',
        'median_spending': 'Median transaction amount for the learner.',
        'spending_variability': 'Standard deviation of transaction amounts for the learner.',
        'num_unique_categories_explored': 'Count of distinct course categories that appear in the learner\'s transaction history.',
        'diversity_score': 'num_unique_categories_explored divided by the total number of unique course categories in Courses.',
        'learning_depth_index': 'Weighted level-depth score defined as (1*Beginner + 2*Intermediate + 3*Advanced) / (3 * total_enrollments), with 0 for learners having no transactions.'
    }

    return learner_profiles, clustering_ready, feature_dictionary


def save_outputs(learner_profiles: pd.DataFrame, clustering_ready: pd.DataFrame, feature_dictionary: dict) -> None:
    learner_profiles.to_csv(FEATURE_DIR / 'learner_profiles.csv', index=False)
    clustering_ready.to_csv(FEATURE_DIR / 'clustering_ready_features.csv', index=False)
    with open(FEATURE_DIR / 'feature_dictionary.json', 'w', encoding='utf-8') as fh:
        json.dump(feature_dictionary, fh, indent=2)

    validation_summary = {
        'learner_profile_shape': learner_profiles.shape,
        'clustering_ready_shape': clustering_ready.shape,
        'missing_values_in_learner_profiles': learner_profiles.isna().sum().to_dict(),
        'missing_values_in_clustering_ready': clustering_ready.isna().sum().to_dict(),
        'learner_profile_duplicates': int(learner_profiles.duplicated(subset=['UserID']).sum()),
        'clustering_ready_duplicates': int(clustering_ready.duplicated(subset=['UserID']).sum()),
    }
    with open(FEATURE_DIR / 'validation_summary.json', 'w', encoding='utf-8') as fh:
        json.dump(validation_summary, fh, indent=2)


def main() -> None:
    users, courses, transactions = load_stage1_outputs()
    learner_profiles, clustering_ready, feature_dictionary = build_learner_profiles(users, courses, transactions)
    save_outputs(learner_profiles, clustering_ready, feature_dictionary)
    print('Stage 2 completed successfully.')
    print('Learner profiles saved to', FEATURE_DIR / 'learner_profiles.csv')
    print('Clustering-ready features saved to', FEATURE_DIR / 'clustering_ready_features.csv')


if __name__ == '__main__':
    main()
