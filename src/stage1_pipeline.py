from pathlib import Path
import json
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / 'data' / 'EduPro Online Platform (4).xlsx'
OUTPUT_DIR = ROOT / 'output'
PROCESSED_DIR = OUTPUT_DIR / 'data_processed'
FIG_DIR = OUTPUT_DIR / 'figures'
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

SHEETS = ['Users', 'Teachers', 'Courses', 'Transactions']


def load_workbook(path: Path) -> dict[str, pd.DataFrame]:
    workbook = {}
    for sheet in SHEETS:
        df = pd.read_excel(path, sheet_name=sheet)
        workbook[sheet] = df.copy()
    return workbook


def summarize_dataframe(df: pd.DataFrame, name: str) -> dict:
    summary = {
        'name': name,
        'shape': df.shape,
        'columns': list(df.columns),
        'dtypes': df.dtypes.astype(str).to_dict(),
        'missing_values': df.isna().sum().to_dict(),
        'duplicate_rows': int(df.duplicated().sum()),
        'unique_ids': {}
    }
    for col in df.columns:
        if 'ID' in col or 'id' in col:
            summary['unique_ids'][col] = df[col].nunique()
    return summary


def clean_data(workbook: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    cleaned = {}

    users = workbook['Users'].copy()
    teachers = workbook['Teachers'].copy()
    courses = workbook['Courses'].copy()
    transactions = workbook['Transactions'].copy()

    # Basic string normalization
    for df in [users, teachers, courses, transactions]:
        for col in df.select_dtypes(include=['object']).columns:
            df[col] = df[col].astype(str).str.strip()

    # Normalize IDs and key columns to avoid whitespace issues
    for df in [users, teachers, courses, transactions]:
        for col in [c for c in df.columns if 'ID' in c or 'id' in c]:
            df[col] = df[col].astype(str).str.strip()

    # Convert date column
    transactions['TransactionDate'] = pd.to_datetime(transactions['TransactionDate'], errors='coerce')

    # Clean numeric columns
    numeric_cols = ['Age', 'YearsOfExperience', 'TeacherRating', 'CoursePrice', 'CourseDuration', 'CourseRating', 'Amount']
    for col in numeric_cols:
        if col in users.columns:
            users[col] = pd.to_numeric(users[col], errors='coerce')
        if col in teachers.columns:
            teachers[col] = pd.to_numeric(teachers[col], errors='coerce')
        if col in courses.columns:
            courses[col] = pd.to_numeric(courses[col], errors='coerce')
        if col in transactions.columns:
            transactions[col] = pd.to_numeric(transactions[col], errors='coerce')

    # Remove obvious whitespace-only placeholders if present
    for df in [users, teachers, courses, transactions]:
        for col in df.select_dtypes(include=['object']).columns:
            df[col] = df[col].replace({'nan': np.nan, 'None': np.nan, '': np.nan})

    cleaned['Users'] = users
    cleaned['Teachers'] = teachers
    cleaned['Courses'] = courses
    cleaned['Transactions'] = transactions
    return cleaned


def validate_relationships(workbook: dict[str, pd.DataFrame]) -> dict:
    users = workbook['Users']
    teachers = workbook['Teachers']
    courses = workbook['Courses']
    transactions = workbook['Transactions']

    results = {}
    results['users_to_transactions'] = {
        'missing_in_transactions': sorted(set(users['UserID']) - set(transactions['UserID'])),
        'missing_in_users': sorted(set(transactions['UserID']) - set(users['UserID']))
    }
    results['courses_to_transactions'] = {
        'missing_in_transactions': sorted(set(courses['CourseID']) - set(transactions['CourseID'])),
        'missing_in_courses': sorted(set(transactions['CourseID']) - set(courses['CourseID']))
    }
    if 'TeacherID' in courses.columns:
        results['teachers_to_courses'] = {
            'missing_in_courses': sorted(set(teachers['TeacherID']) - set(courses['TeacherID'])),
            'missing_in_teachers': sorted(set(courses['TeacherID']) - set(teachers['TeacherID']))
        }
    else:
        results['teachers_to_courses'] = {
            'status': 'not_available',
            'reason': 'Courses sheet does not contain a TeacherID column in the current workbook schema.'
        }
    return results


def save_processed_data(cleaned: dict[str, pd.DataFrame]) -> None:
    for name, df in cleaned.items():
        path = PROCESSED_DIR / f'{name.lower()}_cleaned.csv'
        df.to_csv(path, index=False)


def make_eda_plots(cleaned: dict[str, pd.DataFrame]) -> None:
    sns.set_theme(style='whitegrid')

    users = cleaned['Users']
    teachers = cleaned['Teachers']
    courses = cleaned['Courses']
    transactions = cleaned['Transactions']

    # User age and gender distribution
    plt.figure(figsize=(8, 5))
    sns.countplot(data=users, x='Gender')
    plt.title('User Gender Distribution')
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'user_gender_distribution.png', dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.histplot(data=users, x='Age', bins=15, kde=True)
    plt.title('User Age Distribution')
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'user_age_distribution.png', dpi=150)
    plt.close()

    # Course distributions
    plt.figure(figsize=(10, 5))
    sns.countplot(data=courses, y='CourseCategory', order=courses['CourseCategory'].value_counts().index)
    plt.title('Course Category Distribution')
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'course_category_distribution.png', dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.countplot(data=courses, x='CourseLevel', order=sorted(courses['CourseLevel'].unique()))
    plt.title('Course Level Distribution')
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'course_level_distribution.png', dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.countplot(data=courses, x='CourseType', order=sorted(courses['CourseType'].unique()))
    plt.title('Course Type Distribution')
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'course_type_distribution.png', dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.histplot(data=courses, x='CourseRating', bins=10)
    plt.title('Course Rating Distribution')
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'course_rating_distribution.png', dpi=150)
    plt.close()

    # Popularity and spending
    course_popularity = transactions.groupby('CourseID').size().reset_index(name='enrollment_count')
    course_popularity = course_popularity.merge(courses[['CourseID', 'CourseName', 'CourseCategory']], on='CourseID', how='left')
    top_courses = course_popularity.sort_values('enrollment_count', ascending=False).head(10)
    plt.figure(figsize=(10, 6))
    sns.barplot(data=top_courses, y='CourseName', x='enrollment_count', orient='h')
    plt.title('Top 10 Most Popular Courses')
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'top_courses_enrollment.png', dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.histplot(transactions['Amount'], bins=15)
    plt.title('Transaction Amount Distribution')
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'transaction_amount_distribution.png', dpi=150)
    plt.close()

    # Enrollment trend over time
    monthly_enrollments = transactions.set_index('TransactionDate').resample('ME').size().reset_index(name='enrollments')
    monthly_enrollments.columns = ['TransactionDate', 'enrollments']
    plt.figure(figsize=(10, 5))
    sns.lineplot(data=monthly_enrollments, x='TransactionDate', y='enrollments')
    plt.title('Monthly Enrollment Trend')
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'monthly_enrollment_trend.png', dpi=150)
    plt.close()


def write_summary_report(summaries: dict, relationships: dict, cleaned: dict[str, pd.DataFrame]) -> None:
    outlier_summary = {}
    numeric_cols = ['Age', 'YearsOfExperience', 'TeacherRating', 'CoursePrice', 'CourseDuration', 'CourseRating', 'Amount']
    for col in numeric_cols:
        for name, df in cleaned.items():
            if col in df.columns:
                series = pd.to_numeric(df[col], errors='coerce').dropna()
                if series.empty:
                    continue
                zscore = (series - series.mean()) / series.std(ddof=0)
                outlier_summary[f'{name}.{col}'] = int((zscore.abs() > 3).sum())

    report = {
        'sheets': summaries,
        'relationships': relationships,
        'notes': {
            'date_column_parsed': 'TransactionDate' in cleaned['Transactions'].columns,
            'numeric_columns_checked': numeric_cols,
            'outlier_check': outlier_summary,
            'cleaning_applied': [
                'Trimmed whitespace from string columns',
                'Converted TransactionDate to datetime',
                'Coerced numeric features to numeric dtype',
                'Retained rows and values without deleting records during Stage 1 cleaning'
            ]
        }
    }
    with open(OUTPUT_DIR / 'stage1_summary.json', 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2)


def main() -> None:
    workbook = load_workbook(DATA_PATH)
    summaries = {name: summarize_dataframe(df, name) for name, df in workbook.items()}
    cleaned = clean_data(workbook)
    relationships = validate_relationships(cleaned)
    save_processed_data(cleaned)
    make_eda_plots(cleaned)
    write_summary_report(summaries, relationships, cleaned)

    print('Stage 1 completed successfully.')
    print('Created files:')
    for path in sorted([p for p in OUTPUT_DIR.rglob('*') if p.is_file()]):
        print(path.relative_to(ROOT))


if __name__ == '__main__':
    main()
