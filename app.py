from pathlib import Path
import json
import pandas as pd
import streamlit as st
import plotly.express as px

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / 'output'
DATA_DIR = OUTPUT_DIR / 'data_processed'
CLUSTER_DIR = OUTPUT_DIR / 'clustering'
STAGE4_DIR = OUTPUT_DIR / 'stage4'
STAGE5_DIR = OUTPUT_DIR / 'stage5'

REQUIRED_FILES = {
    'users': DATA_DIR / 'users_cleaned.csv',
    'courses': DATA_DIR / 'courses_cleaned.csv',
    'transactions': DATA_DIR / 'transactions_cleaned.csv',
    'learner_profiles': CLUSTER_DIR / 'learner_profiles_with_clusters.csv',
    'cluster_summary': CLUSTER_DIR / 'cluster_summary.csv',
    'cluster_interpretation': STAGE4_DIR / 'cluster_interpretation.csv',
    'cluster_personas': STAGE4_DIR / 'cluster_personas.csv',
    'top5': STAGE5_DIR / 'top_5_recommendations.csv',
    'top10': STAGE5_DIR / 'top_10_recommendations.csv',
    'explanations': STAGE5_DIR / 'recommendation_explanations.csv',
    'metrics': STAGE5_DIR / 'recommendation_metrics.json',
    'validation': STAGE5_DIR / 'recommendation_validation.json',
}


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f'Missing required file: {path}')
    return pd.read_csv(path)


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f'Missing required file: {path}')
    with open(path, 'r', encoding='utf-8') as fh:
        return json.load(fh)


@st.cache_data
def load_dashboard_data() -> dict:
    data = {}
    for name, path in REQUIRED_FILES.items():
        if path.suffix == '.csv':
            data[name] = load_csv(path)
        elif path.suffix == '.json':
            data[name] = load_json(path)
    return data


def validate_required_columns(data: dict) -> None:
    required_columns = {
        'users': ['UserID'],
        'courses': ['CourseID', 'CourseName', 'CourseCategory', 'CourseLevel', 'CourseType', 'CourseRating'],
        'transactions': ['UserID', 'CourseID', 'TransactionDate'],
        'learner_profiles': ['UserID', 'Cluster'],
        'cluster_interpretation': ['ClusterID', 'LearnerCount'],
        'cluster_personas': ['ClusterID', 'PersonaName'],
        'top5': ['UserID', 'Cluster', 'CourseID', 'CourseName', 'RecommendationScore', 'Explanation'],
        'top10': ['UserID', 'Cluster', 'CourseID', 'CourseName', 'RecommendationScore', 'Explanation'],
        'explanations': ['UserID', 'CourseID', 'Explanation', 'RecommendationScore', 'Rank'],
    }
    for name, columns in required_columns.items():
        missing = [col for col in columns if col not in data[name].columns]
        if missing:
            raise ValueError(f'Missing columns in {name}: {missing}')


def format_metric_value(value):
    if isinstance(value, float):
        if 0 <= value <= 1:
            return f'{value:.1%}'
        return f'{value:.4f}'
    if isinstance(value, bool):
        return 'Yes' if value else 'No'
    return value


def build_cluster_distribution(data: dict) -> pd.DataFrame:
    cluster_summary = data['cluster_interpretation'][['ClusterID', 'LearnerCount']].copy()
    personas = data['cluster_personas'][['ClusterID', 'PersonaName']].copy()
    return cluster_summary.merge(personas, on='ClusterID', how='left').fillna({'PersonaName': 'Unassigned'})


def main() -> None:
    st.set_page_config(page_title='EduPro Recommendation Dashboard', page_icon='🎓', layout='wide')
    st.title('EduPro Recommendation Dashboard')
    st.caption('Interactive overview of learner segments, personas, and precomputed recommendations from verified Stage 4–5 outputs.')

    try:
        data = load_dashboard_data()
        validate_required_columns(data)
    except (FileNotFoundError, ValueError) as exc:
        st.error(f'Unable to load dashboard data: {exc}')
        st.stop()

    st.sidebar.header('Learner selection')
    learner_ids = sorted(data['learner_profiles']['UserID'].astype(str).tolist())
    selected_user = st.sidebar.selectbox('Select learner/UserID', learner_ids, index=0)

    learner_profile = data['learner_profiles'][data['learner_profiles']['UserID'].astype(str) == selected_user]
    if learner_profile.empty:
        st.error('Selected learner could not be found in the learner profile data.')
        st.stop()

    learner_profile = learner_profile.iloc[0]
    cluster_id = int(learner_profile['Cluster'])
    persona_row = data['cluster_personas'][data['cluster_personas']['ClusterID'] == cluster_id]
    persona = persona_row.iloc[0] if not persona_row.empty else None
    cluster_summary = data['cluster_interpretation'][data['cluster_interpretation']['ClusterID'] == cluster_id]
    cluster_info = cluster_summary.iloc[0] if not cluster_summary.empty else None

    learner_recommendations_top5 = data['top5'][data['top5']['UserID'].astype(str) == selected_user].copy()
    learner_recommendations_top10 = data['top10'][data['top10']['UserID'].astype(str) == selected_user].copy()

    proxy_metrics = data['metrics'].get('proxy_metrics', {}) if isinstance(data['metrics'], dict) else {}
    validation = data['validation'] if isinstance(data['validation'], dict) else {}

    st.info('This dashboard uses the existing Stage 4 and Stage 5 outputs as the source of truth and does not regenerate recommendations.')

    overview_tab, recommendations_tab, persona_tab, analytics_tab, validation_tab = st.tabs([
        'Overview',
        'Learner Recommendations',
        'Learner Persona',
        'Analytics',
        'Validation & Metrics',
    ])

    with overview_tab:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric('Learners', len(data['learner_profiles']))
        with col2:
            st.metric('Courses', len(data['courses']))
        with col3:
            st.metric('Clusters', data['cluster_interpretation']['ClusterID'].nunique())

        st.subheader('Selected learner profile')
        profile_data = {
            'UserID': selected_user,
            'Cluster': cluster_id,
            'Age': learner_profile.get('Age', None),
            'Gender': learner_profile.get('Gender', None),
            'Total courses enrolled': learner_profile.get('total_courses_enrolled', None),
            'Enrollment frequency': learner_profile.get('enrollment_frequency', None),
            'Total spending': learner_profile.get('total_spending', None),
            'Preferred category': learner_profile.get('preferred_course_category', None),
            'Preferred level': learner_profile.get('preferred_course_level', None),
            'Preferred type': learner_profile.get('preferred_course_type', None),
        }
        st.json(profile_data)

    with recommendations_tab:
        st.subheader(f'Selected learner: {selected_user}')
        if learner_recommendations_top5.empty:
            st.warning('No Top 5 recommendations were found for this learner.')
        else:
            display_top5 = learner_recommendations_top5[[
                'Rank', 'CourseName', 'CourseCategory', 'CourseLevel', 'CourseType', 'CourseRating', 'RecommendationScore', 'Explanation'
            ]].copy()
            display_top5 = display_top5.sort_values('Rank').reset_index(drop=True)
            display_top5 = display_top5.fillna({'CourseRating': 'N/A', 'Explanation': 'No reason available'})
            st.dataframe(display_top5, use_container_width=True, hide_index=True)

        with st.expander('Top 10 Recommendations', expanded=False):
            if learner_recommendations_top10.empty:
                st.warning('No Top 10 recommendations were found for this learner.')
            else:
                display_top10 = learner_recommendations_top10[[
                    'Rank', 'CourseName', 'CourseCategory', 'CourseLevel', 'CourseType', 'CourseRating', 'RecommendationScore', 'Explanation'
                ]].copy()
                display_top10 = display_top10.sort_values('Rank').reset_index(drop=True)
                display_top10 = display_top10.fillna({'CourseRating': 'N/A', 'Explanation': 'No reason available'})
                st.dataframe(display_top10, use_container_width=True, hide_index=True)

        st.subheader('Recommendation Summary')
        if learner_recommendations_top5.empty:
            st.info('No recommendation summary available for this learner.')
        else:
            summary_cols = st.columns(3)
            with summary_cols[0]:
                st.metric('Number of recommendations', len(learner_recommendations_top5))
            with summary_cols[1]:
                st.metric('Average recommendation score', round(float(learner_recommendations_top5['RecommendationScore'].mean()), 4))
            with summary_cols[2]:
                st.metric('Average rating', round(float(learner_recommendations_top5['CourseRating'].mean()), 2))

    with persona_tab:
        if persona is None:
            st.warning('No persona profile was found for this learner cluster.')
        else:
            st.markdown(f'**Persona:** {persona["PersonaName"]}')
            st.write(persona.get('BehavioralDescription', 'No text available'))
            if cluster_info is not None:
                st.write(f"Preferred category: {cluster_info.get('PreferredCategory', 'N/A')} | Preferred level: {cluster_info.get('PreferredLevel', 'N/A')} | Preferred type: {cluster_info.get('PreferredCourseType', 'N/A')}")
            with st.expander('Persona details', expanded=False):
                st.json({
                    'Engagement': persona.get('EngagementLevel', None),
                    'Spending behavior': persona.get('SpendingBehavior', None),
                    'Learning depth': persona.get('LearningDepth', None),
                    'Course level preference': persona.get('CourseLevelPreference', None),
                    'Course type preference': persona.get('CourseTypePreference', None),
                    'Key characteristics': persona.get('KeyCharacteristics', None),
                })

    with analytics_tab:
        st.subheader('Cluster / Persona Distribution')
        cluster_distribution = build_cluster_distribution(data)
        if not cluster_distribution.empty:
            fig_clusters = px.bar(
                cluster_distribution,
                x='PersonaName',
                y='LearnerCount',
                color='PersonaName',
                text='LearnerCount',
                title='Learner distribution by cluster persona',
            )
            fig_clusters.update_layout(xaxis_title='Persona', yaxis_title='Learner count')
            st.plotly_chart(fig_clusters, use_container_width=True)

        st.subheader('Recommendation Score Analysis')
        top5_scores = learner_recommendations_top5[['RecommendationScore']].copy()
        if not top5_scores.empty:
            fig_scores = px.histogram(
                top5_scores,
                x='RecommendationScore',
                nbins=20,
                title='Distribution of Top 5 recommendation scores',
            )
            fig_scores.update_layout(xaxis_title='Recommendation score', yaxis_title='Count')
            st.plotly_chart(fig_scores, use_container_width=True)

        score_cols = st.columns(2)
        with score_cols[0]:
            st.metric('Average Top 5 recommendation score', round(float(proxy_metrics.get('average_recommendation_score_top5', top5_scores['RecommendationScore'].mean() if not top5_scores.empty else 0.0)), 4))
        with score_cols[1]:
            st.metric('Average Top 10 recommendation score', round(float(proxy_metrics.get('average_recommendation_score_top10', 0.0)), 4))

        st.subheader('Course Rating Analysis')
        rating_frame = pd.DataFrame({
            'Group': ['Top 5', 'Top 10'],
            'Average rating': [
                float(proxy_metrics.get('average_recommended_rating_top5', 0.0)),
                float(proxy_metrics.get('average_recommended_rating_top10', 0.0)),
            ],
        })
        fig_ratings = px.bar(
            rating_frame,
            x='Group',
            y='Average rating',
            color='Group',
            text='Average rating',
            title='Average recommended course rating by recommendation set',
        )
        fig_ratings.update_layout(xaxis_title='Recommendation set', yaxis_title='Average course rating')
        st.plotly_chart(fig_ratings, use_container_width=True)

        st.subheader('Category Distribution')
        category_counts = learner_recommendations_top5['CourseCategory'].fillna('Unknown').value_counts().reset_index()
        category_counts.columns = ['CourseCategory', 'Count']
        if not category_counts.empty:
            fig_categories = px.bar(
                category_counts,
                x='CourseCategory',
                y='Count',
                color='CourseCategory',
                text='Count',
                title='Distribution of recommended course categories in Top 5',
            )
            fig_categories.update_layout(xaxis_title='Course category', yaxis_title='Count')
            st.plotly_chart(fig_categories, use_container_width=True)

    with validation_tab:
        st.subheader('Recommendation performance and validation')
        metric_items = [
            ('Top 5 coverage', proxy_metrics.get('coverage_top5')),
            ('Top 10 coverage', proxy_metrics.get('coverage_top10')),
            ('Average Top 5 score', proxy_metrics.get('average_recommendation_score_top5')),
            ('Average Top 10 score', proxy_metrics.get('average_recommendation_score_top10')),
            ('Preferred category match rate', proxy_metrics.get('preferred_category_match_rate_top5')),
            ('Preferred level match rate', proxy_metrics.get('preferred_level_match_rate_top5')),
            ('Preferred course type match rate', proxy_metrics.get('preferred_type_match_rate_top5')),
            ('Average recommended course rating', proxy_metrics.get('average_recommended_rating_top5')),
        ]
        metric_cols = st.columns(2)
        for index, (label, value) in enumerate(metric_items):
            with metric_cols[index % 2]:
                st.metric(label, format_metric_value(value))

        with st.expander('Validation checks', expanded=True):
            validation_items = {
                'Duplicate recommendation validation': validation.get('duplicate_recommendations', None),
                'Already-enrolled course exclusion': validation.get('already_enrolled_excluded', None),
                'Score range validation': validation.get('score_range_ok', None),
                'Ranks ordered': validation.get('ranks_ordered', None),
                'Missing course metadata': validation.get('missing_course_metadata', None),
                'Missing reasons': validation.get('missing_reasons', None),
                'Recommendations in courses dataset': validation.get('recommendations_in_courses_dataset', None),
            }
            validation_df = pd.DataFrame({'Check': list(validation_items.keys()), 'Result': list(validation_items.values())})
            st.dataframe(validation_df, hide_index=True, use_container_width=True)

        with st.expander('Source metrics JSON', expanded=False):
            st.json(data['metrics'])
            st.json(data['validation'])

    st.success('Learner recommendation experience loaded successfully.')


if __name__ == '__main__':
    main()
