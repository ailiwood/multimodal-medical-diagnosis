#!/usr/bin/env python3
"""
Comprehensive data analysis for CRPC prediction dataset.
This script analyzes the CRPC dataset, provides statistics, visualizations,
and insights to help understand the data better.

Usage:
  python data_new_analysis.py [csv_file_path]
  
  If csv_file_path is provided, it will be used instead of the default.
  Otherwise, the script will use 'data_new.csv' in the same directory.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, confusion_matrix, roc_curve
from scipy.stats import ttest_ind
import warnings
import re
from datetime import datetime

# Check if a file path is provided as command line argument
if len(sys.argv) > 1:
    DATA_PATH = sys.argv[1]
    print(f"Using provided data file: {DATA_PATH}")
else:
    # Default path
    DATA_PATH = os.path.join(os.path.dirname(__file__), 'data_new.csv')
    print(f"Using default data file: {DATA_PATH}")

# Set up output directory with timestamp for unique runs
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = os.path.join(os.path.dirname(DATA_PATH), f'analysis_results_{timestamp}')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Configure visualization settings
plt.style.use('seaborn-v0_8-whitegrid')
sns.set(font_scale=1.2)
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['savefig.bbox'] = 'tight'
warnings.filterwarnings('ignore')

def load_data():
    """Load the CRPC dataset and perform initial preprocessing."""
    print(f"Loading data from {DATA_PATH}")
    try:
        df = pd.read_csv(DATA_PATH)
        print(f"Successfully loaded data with {df.shape[0]} rows and {df.shape[1]} columns")
        
        # Print column names to help identify the target variable
        print("\nColumns in the dataset:")
        for i, col in enumerate(df.columns):
            print(f"  {i}: {col}")
        
        # Check for target variable
        target_col = None
        possible_target_cols = ['CRPC', 'crpc', 'Target', 'target', 'label', 'Label', 'Class', 'class']
        
        for col in possible_target_cols:
            if col in df.columns:
                target_col = col
                break
        
        # If no standard target column name found, try to guess based on binary columns
        if target_col is None:
            binary_cols = []
            for col in df.columns:
                unique_vals = df[col].dropna().unique()
                if len(unique_vals) == 2 and set(unique_vals).issubset({0, 1, '0', '1', True, False}):
                    binary_cols.append(col)
            
            if binary_cols:
                print("\nPossible binary target columns found:")
                for i, col in enumerate(binary_cols):
                    print(f"  {i}: {col}")
                
                # Use the first binary column as target
                target_col = binary_cols[0]
                print(f"\nUsing '{target_col}' as the target column. Edit the script if this is incorrect.")
        
        # If still no target column, create a dummy one for analysis
        if target_col is None:
            print("\nNo suitable target column found. Creating a dummy target column for analysis.")
            df['CRPC'] = 0  # All negative dummy class
            target_col = 'CRPC'
        
        # Standardize to CRPC for the rest of the analysis
        if target_col != 'CRPC':
            print(f"\nRenaming target column '{target_col}' to 'CRPC' for analysis")
            df['CRPC'] = df[target_col]
        
        # Print class distribution
        crpc_vals = df['CRPC'].value_counts(dropna=False)
        print("\nClass distribution:")
        for val, count in crpc_vals.items():
            print(f"  - {'Missing' if pd.isna(val) else f'CRPC={val}'}: {count} ({count/len(df):.2%})")
        
        # Ensure target is numeric (convert 'True'/'False' strings if needed)
        if df['CRPC'].dtype == 'object':
            print("\nConverting target to numeric values...")
            # Try to convert text values to numeric
            mapping = {'True': 1, 'False': 0, 'true': 1, 'false': 0, 'Yes': 1, 'No': 0, 'yes': 1, 'no': 0, 
                      'Positive': 1, 'Negative': 0, 'positive': 1, 'negative': 0}
            
            df['CRPC'] = df['CRPC'].map(mapping).fillna(df['CRPC'])
            
            # If still not numeric, force convert
            if df['CRPC'].dtype == 'object':
                df['CRPC'] = pd.to_numeric(df['CRPC'], errors='coerce')
        
        # Handle NaN values in target
        if pd.isna(df['CRPC']).sum() > 0:
            print(f"\nTreating missing target values as negative (0): {pd.isna(df['CRPC']).sum()} values")
            df['CRPC'] = df['CRPC'].fillna(0)
        
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        # Try to continue with basic analysis even if there's an error
        try:
            df = pd.read_csv(DATA_PATH)
            print("Attempting to continue with basic exploratory analysis without target variable")
            df['CRPC'] = 0  # Create dummy target for compatibility
            return df
        except:
            print("Failed to load dataset for basic analysis. Please check the file path.")
            return None

def analyze_basic_statistics(df):
    """Analyze basic statistics of the dataset."""
    print("\n" + "="*80)
    print("BASIC STATISTICS")
    print("="*80)
    
    # Summary statistics
    print("\nSummary statistics:")
    stats = df.describe().T
    stats['missing'] = df.isnull().sum()
    stats['missing_pct'] = df.isnull().mean() * 100
    print(stats)
    
    # Save statistics to CSV
    stats.to_csv(os.path.join(OUTPUT_DIR, 'basic_statistics.csv'))
    
    # Data types
    print("\nData types:")
    dtypes = df.dtypes.to_frame(name='dtype')
    dtypes['unique_values'] = [df[col].nunique() for col in df.columns]
    print(dtypes)
    
    # Missing values analysis
    missing = pd.DataFrame({
        'missing_count': df.isnull().sum(),
        'missing_percent': df.isnull().mean() * 100
    }).sort_values('missing_percent', ascending=False)
    
    print("\nMissing values analysis:")
    print(missing[missing['missing_count'] > 0])
    
    # Visualize missing values
    plt.figure(figsize=(12, 6))
    sns.heatmap(df.isnull(), cbar=False, cmap='viridis', yticklabels=False)
    plt.title('Missing Values Heatmap')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'missing_values_heatmap.png'))
    
    return missing

def analyze_distributions(df):
    """Analyze and visualize distributions of features."""
    print("\n" + "="*80)
    print("FEATURE DISTRIBUTIONS")
    print("="*80)
    
    # Select numerical columns
    numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    # Exclude CRPC from numerical columns for distribution analysis
    if 'CRPC' in numerical_cols:
        numerical_cols.remove('CRPC')
    
    # Histograms for all numerical features
    print("\nGenerating histograms for all numerical features...")
    fig, axes = plt.subplots(nrows=len(numerical_cols)//3 + (1 if len(numerical_cols)%3 > 0 else 0), 
                             ncols=3, figsize=(18, len(numerical_cols)*2))
    axes = axes.flatten()
    
    for i, col in enumerate(numerical_cols):
        if i < len(axes):
            sns.histplot(df[col].dropna(), kde=True, ax=axes[i])
            axes[i].set_title(f'Distribution of {col}')
            axes[i].set_xlabel('')
    
    # Hide empty subplots
    for j in range(i+1, len(axes)):
        axes[j].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'feature_distributions.png'))
    
    # Box plots to identify outliers
    print("Generating box plots to identify outliers...")
    plt.figure(figsize=(16, 10))
    
    # Take top 15 features if there are too many
    cols_to_plot = numerical_cols[:15] if len(numerical_cols) > 15 else numerical_cols
    
    plt.boxplot([df[col].dropna() for col in cols_to_plot], labels=cols_to_plot, vert=False)
    plt.title('Box Plots (Potential Outliers)')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'boxplots_outliers.png'))
    
    # Analyze PSA values across time points
    psa_cols = [col for col in df.columns if col.startswith('PSA_')]
    if len(psa_cols) >= 2:
        print("\nAnalyzing PSA values across time points...")
        
        # Create a melted DataFrame for PSA time series
        psa_data = []
        for col in psa_cols:
            # Extract time point from column name (e.g., PSA_1M → 1M)
            time_point = col.split('_')[1] 
            temp_df = df[[col, 'CRPC']].copy()
            temp_df['time_point'] = time_point
            temp_df.rename(columns={col: 'PSA_value'}, inplace=True)
            psa_data.append(temp_df)
        
        psa_df = pd.concat(psa_data)
        
        # Box plot of PSA by time point and CRPC status
        plt.figure(figsize=(14, 8))
        sns.boxplot(x='time_point', y='PSA_value', hue='CRPC', data=psa_df)
        plt.title('PSA Values by Time Point and CRPC Status')
        plt.yscale('log')  # Log scale for better visualization
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'psa_by_timepoint.png'))
        
        # For each time point, compare PSA values between CRPC positive and negative
        print("\nPSA values comparison between CRPC positive and negative patients:")
        for time_point in psa_df['time_point'].unique():
            subset = psa_df[psa_df['time_point'] == time_point]
            pos_values = subset[subset['CRPC'] == 1]['PSA_value'].dropna()
            neg_values = subset[subset['CRPC'] == 0]['PSA_value'].dropna()
            
            if len(pos_values) > 0 and len(neg_values) > 0:
                # Calculate mean, median, and p-value
                pos_mean = pos_values.mean()
                neg_mean = neg_values.mean()
                pos_median = pos_values.median()
                neg_median = neg_values.median()
                
                # T-test if enough samples
                if len(pos_values) >= 5 and len(neg_values) >= 5:
                    try:
                        _, p_value = ttest_ind(pos_values, neg_values, equal_var=False, nan_policy='omit')
                    except:
                        p_value = np.nan
                else:
                    p_value = np.nan
                
                print(f"  {time_point}: CRPC+ mean={pos_mean:.2f}, median={pos_median:.2f} | "
                      f"CRPC- mean={neg_mean:.2f}, median={neg_median:.2f} | "
                      f"p-value={p_value:.4f}")

def analyze_correlations(df):
    """Analyze correlations between features."""
    print("\n" + "="*80)
    print("CORRELATION ANALYSIS")
    print("="*80)
    
    # Select numerical columns
    numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    # Ensure we have enough numerical columns for correlation analysis
    if len(numerical_cols) < 2:
        print("Not enough numerical columns for correlation analysis.")
        return None
    
    # Check for constant columns (these cause issues in correlation)
    constant_cols = [col for col in numerical_cols if df[col].nunique() <= 1]
    if constant_cols:
        print(f"Removing {len(constant_cols)} constant columns from correlation analysis: {constant_cols}")
        numerical_cols = [col for col in numerical_cols if col not in constant_cols]
    
    # Ensure we still have enough columns after removing constants
    if len(numerical_cols) < 2:
        print("Not enough numerical columns for correlation analysis after removing constants.")
        return None
        
    # Compute correlation matrix
    print(f"\nComputing correlation matrix for {len(numerical_cols)} numerical columns...")
    corr = df[numerical_cols].corr()
    
    # Handle NaN values in correlation matrix
    if corr.isnull().any().any():
        print("Warning: NaN values found in correlation matrix. Replacing with zeros.")
        corr = corr.fillna(0)
    
    # Save correlation matrix to CSV
    corr.to_csv(os.path.join(OUTPUT_DIR, 'correlation_matrix.csv'))
    
    # Plot correlation heatmap
    plt.figure(figsize=(14, 12))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    
    # Limit the heatmap if there are too many features
    if len(numerical_cols) > 25:
        print(f"Too many features ({len(numerical_cols)}) for readable heatmap. Showing top 25 by variance.")
        # Select columns with highest variance
        variances = df[numerical_cols].var().sort_values(ascending=False)
        top_cols = variances.index[:25].tolist()
        plot_corr = corr.loc[top_cols, top_cols]
        mask = np.triu(np.ones_like(plot_corr, dtype=bool))
    else:
        plot_corr = corr
    
    sns.heatmap(plot_corr, mask=mask, cmap=cmap, annot=False, center=0,
                square=True, linewidths=.5, cbar_kws={'shrink': .5})
    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'correlation_heatmap.png'))
    
    # Plot correlation with target variable
    if 'CRPC' in numerical_cols:
        target_corrs = corr['CRPC'].drop('CRPC').sort_values(ascending=False)
        
        print("\nFeature correlations with CRPC (target):")
        print(target_corrs)
        
        # Save target correlations to CSV
        target_corrs.to_frame('Correlation_with_CRPC').to_csv(
            os.path.join(OUTPUT_DIR, 'target_correlations.csv')
        )
        
        # Limit the plot to top and bottom 15 correlations if there are too many
        if len(target_corrs) > 30:
            print(f"Too many features ({len(target_corrs)}) for readable bar plot. Showing top and bottom 15 correlations.")
            top_corrs = target_corrs.head(15)
            bottom_corrs = target_corrs.tail(15)
            plot_corrs = pd.concat([top_corrs, bottom_corrs])
        else:
            plot_corrs = target_corrs
        
        plt.figure(figsize=(12, 8))
        sns.barplot(x=plot_corrs.values, y=plot_corrs.index)
        plt.title('Feature Correlations with CRPC')
        plt.axvline(x=0, color='k', linestyle='--')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'target_correlations.png'))
    
    return corr

def analyze_feature_importance(df):
    """Analyze feature importance using Random Forest and Mutual Information."""
    print("\n" + "="*80)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("="*80)
    
    # Select features and target
    if 'CRPC' not in df.columns:
        print("CRPC column not found. Skipping feature importance analysis.")
        return
    
    # Select numerical columns for feature importance
    numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    if 'CRPC' in numerical_cols:
        numerical_cols.remove('CRPC')
    
    # Skip if not enough features
    if len(numerical_cols) < 2:
        print("Not enough numerical features for importance analysis.")
        return
    
    # Prepare data
    print("\nPreparing data for feature importance analysis...")
    X = df[numerical_cols].copy()
    y = df['CRPC'].copy()
    
    # Check for sufficient class representation
    if y.nunique() < 2:
        print("Target variable has only one class. Skipping feature importance analysis.")
        return
        
    # Check class distribution
    print(f"Class distribution in target: {dict(y.value_counts())}")
    minority_class_count = y.value_counts().min()
    if minority_class_count < 5:
        print(f"Warning: Minority class has only {minority_class_count} samples. Results may be unreliable.")
    
    # Handle missing values
    print("Handling missing values with median imputation...")
    imputer = SimpleImputer(strategy='median')
    X_imputed = pd.DataFrame(
        imputer.fit_transform(X),
        columns=X.columns
    )
    
    # Mutual Information
    print("Computing mutual information scores...")
    try:
        # Convert target to integer to avoid issues
        y_int = y.astype(int)
        
        mi_scores = mutual_info_classif(X_imputed, y_int, random_state=42)
        mi_df = pd.DataFrame({
            'Feature': X.columns,
            'Mutual_Information': mi_scores
        }).sort_values('Mutual_Information', ascending=False)
        
        print("\nMutual Information Scores (higher = more predictive):")
        print(mi_df.head(15))
        
        # Save MI scores to CSV
        mi_df.to_csv(os.path.join(OUTPUT_DIR, 'mutual_information_scores.csv'), index=False)
        
        # Plot MI scores
        plt.figure(figsize=(12, 8))
        sns.barplot(x='Mutual_Information', y='Feature', data=mi_df.head(15))
        plt.title('Feature Importance: Mutual Information')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'mutual_information.png'))
    except Exception as e:
        print(f"Error computing mutual information: {e}")
        print("Continuing with other analyses...")
    
    # Random Forest importance
    try:
        print("\nTraining Random Forest for feature importance...")
        
        # Use stratified split to maintain class distribution
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X_imputed, y, test_size=0.3, random_state=42, stratify=y
            )
        except ValueError as e:
            # If stratification fails (e.g., with too few samples in minority class)
            print(f"Stratified split failed: {e}")
            print("Using regular train-test split instead.")
            X_train, X_test, y_train, y_test = train_test_split(
                X_imputed, y, test_size=0.3, random_state=42
            )
        
        # Use balanced class weights to handle imbalance
        rf = RandomForestClassifier(
            n_estimators=100, 
            random_state=42, 
            class_weight='balanced',
            max_depth=10,  # Limit depth to prevent overfitting
            n_jobs=-1      # Use all processors for faster training
        )
        
        print(f"Fitting Random Forest on {X_train.shape[0]} samples with {X_train.shape[1]} features...")
        rf.fit(X_train, y_train)
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'Feature': X.columns,
            'Importance': rf.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        print("\nRandom Forest Feature Importance:")
        print(feature_importance.head(15))
        
        # Save importance scores to CSV
        feature_importance.to_csv(os.path.join(OUTPUT_DIR, 'rf_feature_importance.csv'), index=False)
        
        # Plot RF importance
        plt.figure(figsize=(12, 8))
        sns.barplot(x='Importance', y='Feature', data=feature_importance.head(15))
        plt.title('Feature Importance: Random Forest')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'rf_importance.png'))
        
        # Model performance
        try:
            y_prob = rf.predict_proba(X_test)[:, 1]
            auc_score = roc_auc_score(y_test, y_prob)
            precision, recall, _ = precision_recall_curve(y_test, y_prob)
            pr_auc = auc(recall, precision)
            
            print(f"\nBaseline Random Forest performance:")
            print(f"  ROC AUC: {auc_score:.4f}")
            print(f"  PR AUC: {pr_auc:.4f}")
            
            # Create ROC curve
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            plt.figure(figsize=(10, 8))
            plt.plot(fpr, tpr, label=f'ROC AUC = {auc_score:.4f}')
            plt.plot([0, 1], [0, 1], 'k--')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('ROC Curve - Random Forest')
            plt.legend(loc='lower right')
            plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, 'rf_roc_curve.png'))
            
            # Create confusion matrix
            y_pred = (y_prob > 0.5).astype(int)
            cm = confusion_matrix(y_test, y_pred)
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
            plt.xlabel('Predicted')
            plt.ylabel('True')
            plt.title('Confusion Matrix - Random Forest')
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, 'rf_confusion_matrix.png'))
            
        except Exception as e:
            print(f"Error computing model performance metrics: {e}")
    
    except Exception as e:
        print(f"Error in Random Forest analysis: {e}")
        print("Continuing with other analyses...")

def analyze_temporal_patterns(df):
    """Analyze temporal patterns in PSA and other time-series features."""
    print("\n" + "="*80)
    print("TEMPORAL PATTERNS ANALYSIS")
    print("="*80)
    
    # Check for PSA time points first
    psa_cols = [col for col in df.columns if col.startswith('PSA_')]
    
    # If no standard PSA columns, try to identify other possible time series data
    if len(psa_cols) < 2:
        print("Standard PSA time point columns not found. Looking for alternative time series data...")
        
        # Look for columns with common time series patterns in names
        time_patterns = ['_1M', '_3M', '_6M', '_1Y', '_T1', '_T2', '_T3', '_T4', 
                         '_MONTH_1', '_MONTH_3', '_MONTH_6', '_1_MONTH', '_3_MONTH', '_6_MONTH',
                         'MONTH1', 'MONTH3', 'MONTH6', 'MONTH_1', 'MONTH_3', 'MONTH_6',
                         '_TIME1', '_TIME2', '_TIME3', 'TIME_1', 'TIME_2', 'TIME_3',
                         '_VISIT1', '_VISIT2', '_VISIT3', 'VISIT_1', 'VISIT_2', 'VISIT_3',
                         '_PRE', '_POST', 'PRE_', 'POST_']
        
        potential_ts_cols = []
        for pattern in time_patterns:
            pattern_cols = [col for col in df.columns if pattern.lower() in col.lower()]
            if pattern_cols:
                potential_ts_cols.extend(pattern_cols)
        
        if potential_ts_cols:
            print(f"Found {len(potential_ts_cols)} potential time series columns: {potential_ts_cols}")
            # Try to group them by prefix
            prefixes = {}
            for col in potential_ts_cols:
                # Try to extract prefix (e.g., 'PSA' from 'PSA_1M')
                parts = col.split('_')
                if len(parts) > 1:
                    prefix = parts[0]
                    if prefix not in prefixes:
                        prefixes[prefix] = []
                    prefixes[prefix].append(col)
            
            # Find prefix with most columns
            if prefixes:
                best_prefix = max(prefixes.items(), key=lambda x: len(x[1]))
                if len(best_prefix[1]) >= 2:
                    print(f"Using '{best_prefix[0]}' columns as time series: {best_prefix[1]}")
                    psa_cols = best_prefix[1]
                    
        # If still not enough columns, look for numerical columns that might form sequences
        if len(psa_cols) < 2:
            print("No clear time series columns found. Skipping temporal analysis.")
            return
    
    print(f"\nAnalyzing temporal patterns across {len(psa_cols)} time points...")
    
    # Calculate PSA velocity (rate of change)
    try:
        # Try to extract time information from column names
        time_to_months = {}
        for col in psa_cols:
            # Common patterns: PSA_1M, PSA_3M, PSA_6M, PSA_1Y
            if '_1M' in col or '_MONTH1' in col or '_MONTH_1' in col or '_1_MONTH' in col:
                time_to_months[col] = 1
            elif '_3M' in col or '_MONTH3' in col or '_MONTH_3' in col or '_3_MONTH' in col:
                time_to_months[col] = 3
            elif '_6M' in col or '_MONTH6' in col or '_MONTH_6' in col or '_6_MONTH' in col:
                time_to_months[col] = 6
            elif '_12M' in col or '_1Y' in col or '_YEAR1' in col or '_YEAR_1' in col or '_1_YEAR' in col:
                time_to_months[col] = 12
            # Numeric patterns like T1, T2, etc.
            elif '_T1' in col or '_TIME1' in col or '_VISIT1' in col:
                time_to_months[col] = 1
            elif '_T2' in col or '_TIME2' in col or '_VISIT2' in col:
                time_to_months[col] = 2
            elif '_T3' in col or '_TIME3' in col or '_VISIT3' in col:
                time_to_months[col] = 3
            elif '_T4' in col or '_TIME4' in col or '_VISIT4' in col:
                time_to_months[col] = 4
            # Pre/Post patterns
            elif '_PRE' in col or 'PRE_' in col:
                time_to_months[col] = 0
            elif '_POST' in col or 'POST_' in col:
                time_to_months[col] = 1
            else:
                # Default to using order of columns for unknown time patterns
                try:
                    # Try to extract a number from the column name
                    import re
                    match = re.search(r'(\d+)', col)
                    if match:
                        time_to_months[col] = int(match.group(1))
                    else:
                        # Use index in psa_cols as relative time
                        time_to_months[col] = psa_cols.index(col) + 1
                except:
                    # If all else fails, use index in list
                    time_to_months[col] = psa_cols.index(col) + 1
        
        print(f"Detected time points: {time_to_months}")
        
        # Calculate velocities between consecutive time points
        velocities = {}
        psa_cols_sorted = sorted(psa_cols, key=lambda x: time_to_months.get(x, 0))
        
        for i in range(len(psa_cols_sorted)-1):
            col1 = psa_cols_sorted[i]
            col2 = psa_cols_sorted[i+1]
            
            if col1 in time_to_months and col2 in time_to_months:
                t1 = time_to_months[col1]
                t2 = time_to_months[col2]
                time_diff = t2 - t1
                
                if time_diff > 0:
                    prefix = col1.split('_')[0] if '_' in col1 else 'Value'
                    velocity_col = f'{prefix}_velocity_{t1}_to_{t2}'
                    df[velocity_col] = (df[col2] - df[col1]) / time_diff
                    velocities[velocity_col] = df[velocity_col]
        
        if velocities:
            # Create a DataFrame for velocities
            vel_df = pd.DataFrame(velocities)
            vel_df['CRPC'] = df['CRPC']
            
            # Box plot of velocities by CRPC status
            plt.figure(figsize=(14, 8))
            vel_melted = vel_df.melt(id_vars=['CRPC'], var_name='Velocity', value_name='Value')
            sns.boxplot(x='Velocity', y='Value', hue='CRPC', data=vel_melted)
            plt.title('Value Change Rate by CRPC Status')
            plt.yscale('symlog')  # Symmetric log scale for better visualization
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, 'velocity_boxplot.png'))
            
            # Compare velocities between CRPC positive and negative
            print("\nValue change rate comparison between CRPC positive and negative patients:")
            for vel_col in velocities.keys():
                pos_values = vel_df[vel_df['CRPC'] == 1][vel_col].dropna()
                neg_values = vel_df[vel_df['CRPC'] == 0][vel_col].dropna()
                
                if len(pos_values) > 0 and len(neg_values) > 0:
                    # Calculate mean, median, and p-value
                    pos_mean = pos_values.mean()
                    neg_mean = neg_values.mean()
                    pos_median = pos_values.median()
                    neg_median = neg_values.median()
                    
                    # T-test if enough samples
                    if len(pos_values) >= 5 and len(neg_values) >= 5:
                        try:
                            _, p_value = ttest_ind(pos_values, neg_values, equal_var=False, nan_policy='omit')
                        except:
                            p_value = np.nan
                    else:
                        p_value = np.nan
                    
                    print(f"  {vel_col}: CRPC+ mean={pos_mean:.2f}, median={pos_median:.2f} | "
                          f"CRPC- mean={neg_mean:.2f}, median={neg_median:.2f} | "
                          f"p-value={p_value:.4f}")
            
        # Plot value trends by CRPC status
        plt.figure(figsize=(14, 8))
        
        # Convert data to long format for time series plot
        psa_data = []
        for col in psa_cols_sorted:
            if col in time_to_months:
                month = time_to_months[col]
                temp_df = df[['CRPC', col]].copy()
                temp_df['TimePoint'] = month
                prefix = col.split('_')[0] if '_' in col else 'Value'
                temp_df.rename(columns={col: prefix+'_value'}, inplace=True)
                psa_data.append(temp_df)
        
        if psa_data:
            psa_long = pd.concat(psa_data)
            value_col = [col for col in psa_long.columns if col.endswith('_value')][0]
            
            # Compute mean value by time point and CRPC status
            psa_grouped = psa_long.groupby(['TimePoint', 'CRPC'])[value_col].agg(['mean', 'median', 'std']).reset_index()
            
            # Plot mean trend
            for crpc_val in psa_grouped['CRPC'].unique():
                subset = psa_grouped[psa_grouped['CRPC'] == crpc_val]
                plt.errorbar(subset['TimePoint'], subset['mean'], yerr=subset['std'], 
                           label=f'CRPC={crpc_val}', marker='o', capsize=5)
            
            plt.title(f'{value_col.replace("_value", "")} Trend by CRPC Status')
            plt.xlabel('Time Point')
            plt.ylabel(f'Mean {value_col.replace("_value", "")} (with std error)')
            plt.legend()
            plt.grid(True, linestyle='--', alpha=0.7)
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, 'time_series_trend.png'))
            
    except Exception as e:
        print(f"Error in temporal analysis: {e}")
        print("Continuing with other analyses...")

def perform_dimensionality_reduction(df):
    """Perform dimensionality reduction using PCA."""
    print("\n" + "="*80)
    print("DIMENSIONALITY REDUCTION")
    print("="*80)
    
    # Select numerical columns
    numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    # Exclude CRPC from numerical columns
    if 'CRPC' in numerical_cols:
        numerical_cols.remove('CRPC')
    
    # Skip if not enough features
    if len(numerical_cols) < 3:
        print("Not enough numerical features for PCA.")
        return
    
    # Prepare data
    print("\nPreparing data for PCA...")
    X = df[numerical_cols].copy()
    
    # Handle missing values
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(X)
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)
    
    try:
        # Apply PCA
        print("Applying PCA...")
        pca = PCA()
        pca_result = pca.fit_transform(X_scaled)
        
        # Explained variance
        explained_variance = pca.explained_variance_ratio_
        cumulative_variance = np.cumsum(explained_variance)
        
        # Print variance explained
        print("\nVariance explained by principal components:")
        for i, (var, cum_var) in enumerate(zip(explained_variance, cumulative_variance)):
            if i < 10:  # Print first 10 components
                print(f"  PC{i+1}: {var:.4f} ({cum_var:.4f} cumulative)")
        
        # Plot explained variance
        plt.figure(figsize=(12, 6))
        plt.bar(range(1, len(explained_variance) + 1), explained_variance, alpha=0.7)
        plt.step(range(1, len(cumulative_variance) + 1), cumulative_variance, where='mid', label='Cumulative Explained Variance')
        plt.axhline(y=0.8, color='r', linestyle='--', label='80% Threshold')
        plt.xlabel('Principal Components')
        plt.ylabel('Explained Variance Ratio')
        plt.title('PCA: Explained Variance by Component')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'pca_explained_variance.png'))
        
        # Create a dataframe with PCA results
        pca_df = pd.DataFrame(
            data=pca_result[:, :2],
            columns=['PC1', 'PC2']
        )
        pca_df['CRPC'] = df['CRPC'].values
        
        # Plot PCA results
        plt.figure(figsize=(12, 10))
        sns.scatterplot(x='PC1', y='PC2', hue='CRPC', data=pca_df, palette='viridis', s=100, alpha=0.7)
        plt.title('PCA: First Two Principal Components')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'pca_visualization.png'))
        
        # Feature contributions to first two PCs
        components = pd.DataFrame(
            pca.components_[:2, :],
            columns=numerical_cols,
            index=['PC1', 'PC2']
        )
        
        print("\nFeature contributions to first two principal components:")
        print(components)
        
        # Plot feature contributions
        plt.figure(figsize=(14, 10))
        sns.heatmap(components, cmap='coolwarm', annot=True, fmt=".2f", cbar=True)
        plt.title('Feature Contributions to PCs')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'pca_feature_contributions.png'))
        
    except Exception as e:
        print(f"Error in PCA analysis: {e}")

def generate_summary_report(df, missing_data):
    """Generate a comprehensive summary report."""
    print("\n" + "="*80)
    print("SUMMARY REPORT")
    print("="*80)
    
    # Total samples and features
    total_samples = df.shape[0]
    total_features = df.shape[1]
    
    # Class distribution
    crpc_pos = (df['CRPC'] == 1).sum()
    crpc_neg = (df['CRPC'] == 0).sum()
    
    # Missing data summary
    missing_features = missing_data[missing_data['missing_count'] > 0].shape[0]
    severely_missing = missing_data[missing_data['missing_percent'] > 20].shape[0]
    
    # Write summary
    summary = [
        f"Dataset Summary for CRPC Prediction",
        f"===============================",
        f"",
        f"Total samples: {total_samples}",
        f"Total features: {total_features}",
        f"",
        f"Class Distribution:",
        f"  - CRPC Positive: {crpc_pos} ({crpc_pos/total_samples:.2%})",
        f"  - CRPC Negative: {crpc_neg} ({crpc_neg/total_samples:.2%})",
        f"  - Class imbalance ratio: {crpc_neg/crpc_pos:.2f}",
        f"",
        f"Missing Data:",
        f"  - Features with missing values: {missing_features} ({missing_features/total_features:.2%})",
        f"  - Features with >20% missing: {severely_missing} ({severely_missing/total_features:.2%})",
        f"",
        f"Key Features by Modality:",
    ]
    
    # Add feature groups
    feature_groups = {
        "Patient Demographics": [col for col in df.columns if col.startswith("Pat_")],
        "PSA Measurements": [col for col in df.columns if col.startswith("PSA_")],
        "PSA Dynamics": [col for col in df.columns if col.startswith("DPSA_")],
        "Gleason Score": [col for col in df.columns if "Gleason" in col],
        "Treatment": [col for col in df.columns if "ADT" in col or "GT" in col],
    }
    
    for group_name, features in feature_groups.items():
        if features:
            summary.append(f"  - {group_name}: {', '.join(features)}")
    
    # Add data quality notes
    summary.extend([
        f"",
        f"Data Quality Notes:",
        f"  - {'High' if severely_missing / total_features < 0.1 else 'Moderate' if severely_missing / total_features < 0.3 else 'Poor'} data completeness",
        f"  - {'Balanced' if 0.3 <= crpc_pos/total_samples <= 0.7 else 'Imbalanced'} class distribution",
    ])
    
    # Print and save summary
    print("\n".join(summary))
    
    with open(os.path.join(OUTPUT_DIR, 'summary_report.txt'), 'w') as f:
        f.write("\n".join(summary))
    
    return summary

def main():
    """Main function to run the analysis."""
    print("="*80)
    print("CRPC DATASET ANALYSIS")
    print("="*80)
    print(f"Analysis results will be saved to: {OUTPUT_DIR}")
    
    # Load data
    df = load_data()
    if df is None:
        print("Failed to load data. Exiting.")
        return
    
    # Run each analysis step independently, catching exceptions to ensure script continues
    results = {
        "basic_statistics": None,
        "distributions": False,
        "correlations": False,
        "feature_importance": False,
        "temporal_patterns": False,
        "dimensionality_reduction": False,
        "summary_report": False
    }
    
    # Basic statistics
    try:
        print("\nRunning basic statistics analysis...")
        missing_data = analyze_basic_statistics(df)
        results["basic_statistics"] = missing_data
        results["basic_statistics_completed"] = True
    except Exception as e:
        print(f"Error in basic statistics analysis: {e}")
        # Create a default missing_data object for later use
        missing_data = pd.DataFrame({
            'missing_count': df.isnull().sum(),
            'missing_percent': df.isnull().mean() * 100
        }).sort_values('missing_percent', ascending=False)
        results["basic_statistics"] = missing_data
    
    # Distribution analysis
    try:
        print("\nRunning distribution analysis...")
        analyze_distributions(df)
        results["distributions"] = True
    except Exception as e:
        print(f"Error in distribution analysis: {e}")
    
    # Correlation analysis
    try:
        print("\nRunning correlation analysis...")
        correlation_matrix = analyze_correlations(df)
        results["correlations"] = True
    except Exception as e:
        print(f"Error in correlation analysis: {e}")
    
    # Feature importance analysis
    try:
        print("\nRunning feature importance analysis...")
        analyze_feature_importance(df)
        results["feature_importance"] = True
    except Exception as e:
        print(f"Error in feature importance analysis: {e}")
    
    # Temporal patterns analysis
    try:
        print("\nRunning temporal patterns analysis...")
        analyze_temporal_patterns(df)
        results["temporal_patterns"] = True
    except Exception as e:
        print(f"Error in temporal patterns analysis: {e}")
    
    # Dimensionality reduction
    try:
        print("\nRunning dimensionality reduction...")
        perform_dimensionality_reduction(df)
        results["dimensionality_reduction"] = True
    except Exception as e:
        print(f"Error in dimensionality reduction: {e}")
    
    # Generate summary report
    try:
        print("\nGenerating summary report...")
        generate_summary_report(df, results["basic_statistics"])
        results["summary_report"] = True
    except Exception as e:
        print(f"Error generating summary report: {e}")
    
    # Print completion summary
    print("\n" + "="*80)
    print("ANALYSIS COMPLETION SUMMARY")
    print("="*80)
    for analysis, completed in results.items():
        if analysis != "basic_statistics":  # Skip the dataframe object
            status = "✓ Completed" if completed else "✗ Failed"
            print(f"{analysis.replace('_', ' ').title()}: {status}")
    
    print("\nAnalysis complete! Results saved to:", OUTPUT_DIR)

if __name__ == "__main__":
    main() 