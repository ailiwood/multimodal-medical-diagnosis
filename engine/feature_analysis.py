import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
import seaborn as sns
import shap
from sklearn.feature_selection import SelectKBest, mutual_info_classif, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

class FeatureAnalysis:
    """
    A comprehensive feature analysis tool for CRPC prediction models.
    Implements various feature importance measures, SHAP analysis, and visualizations.
    Properly handles and displays feature names in all outputs.
    """
    
    def __init__(self, model, dataloaders, feature_names=None, output_dir='./feature_analysis'):
        """
        Initialize feature analysis tool.
        
        Args:
            model: Trained PyTorch model
            dataloaders: Dict with 'train' and 'val' dataloaders
            feature_names: List of feature names corresponding to input features
            output_dir: Directory to save analysis outputs
        """
        self.model = model
        self.dataloaders = dataloaders
        self.feature_names = feature_names
        self.output_dir = output_dir
        self.device = next(model.parameters()).device
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Set better visualization styling
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 8)
        plt.rcParams['axes.labelsize'] = 12
        plt.rcParams['axes.titlesize'] = 14
        plt.rcParams['xtick.labelsize'] = 10
        plt.rcParams['ytick.labelsize'] = 10
        
    def _extract_feature_names(self, dataloader):
        """
        Extract feature names from dataloader if not provided in initialization.
        Attempts to get column names from the dataset if it's a pandas DataFrame.
        """
        if self.feature_names is not None:
            return
            
        # Try to extract feature names from dataset if available
        dataset = dataloader.dataset
        
        # Handle Subset case
        if hasattr(dataset, 'dataset'):
            dataset = dataset.dataset
            
        # If dataset has a 'numeric_cols' attribute, use it
        if hasattr(dataset, 'numeric_cols'):
            self.feature_names = dataset.numeric_cols
            print(f"Extracted {len(self.feature_names)} feature names from dataset.numeric_cols")
            return
            
        # If dataset has a 'df' attribute with pandas DataFrame, use column names
        if hasattr(dataset, 'df'):
            # Filter to only include numeric columns used as features
            try:
                self.feature_names = [col for col in dataset.df.columns if col != dataset.label_col]
                print(f"Extracted {len(self.feature_names)} feature names from dataset.df.columns")
                return
            except:
                pass
                
        # If we couldn't extract names, use default names
        features_dim = None
        
        # Try to determine feature dimension from first batch
        for batch in dataloader:
            if isinstance(batch, tuple) and len(batch) > 0:
                features = batch[0]
                if isinstance(features, torch.Tensor):
                    features_dim = features.shape[1]
                    break
        
        if features_dim:
            self.feature_names = [f"Feature_{i+1}" for i in range(features_dim)]
            print(f"Using default feature names (Feature_1 to Feature_{features_dim})")
        else:
            self.feature_names = []
            print("Could not determine feature names or dimensions")
    
    def _collect_data(self, loader, max_samples=500):
        """
        Collect features and labels from dataloader for analysis.
        """
        features_list = []
        labels_list = []
        count = 0
        
        for batch in loader:
            # Extract features (first element) and labels (last element)
            x = batch[0]
            y = batch[-1]
            
            features_list.append(x.cpu().numpy())
            labels_list.append(y.cpu().numpy())
            
            count += x.shape[0]
            if count >= max_samples:
                break
        
        if not features_list:
            return np.array([]), np.array([])
            
        features = np.vstack(features_list)
        labels = np.concatenate(labels_list)
        
        return features, labels
    
    def analyze_feature_importance(self, method='shap', num_display=20):
        """
        Analyze feature importance using various methods.
        
        Args:
            method: Method to use ('shap', 'permutation', 'gradient', 'weight')
            num_display: Number of top features to display
            
        Returns:
            DataFrame with feature importance scores
        """
        if method not in ['shap', 'permutation', 'gradient', 'mutual_info', 'f_classif', 'weight']:
            raise ValueError(f"Unknown method: {method}. Choose from 'shap', 'permutation', 'gradient', 'mutual_info', 'f_classif', 'weight'")
        
        # Get validation dataloader for feature importance
        val_loader = self.dataloaders.get('val', next(iter(self.dataloaders.values())))
        
        # Extract feature names if not provided
        self._extract_feature_names(val_loader)
        
        # Collect features and labels
        features, labels = self._collect_data(val_loader)
        
        if len(features) == 0:
            print("No data available for feature importance analysis")
            return pd.DataFrame()
        
        # Calculate feature importance based on method
        if method == 'shap':
            importance_df = self._shap_importance(features, labels, num_display)
        elif method == 'permutation':
            importance_df = self._permutation_importance(features, labels, num_display)
        elif method == 'gradient':
            importance_df = self._gradient_importance(features, labels, num_display)
        elif method == 'mutual_info':
            importance_df = self._mutual_info_importance(features, labels, num_display)
        elif method == 'f_classif':
            importance_df = self._f_classif_importance(features, labels, num_display)
        elif method == 'weight':
            importance_df = self._weight_importance(num_display)
        
        # Ensure feature names are set correctly
        if self.feature_names and len(importance_df) > 0:
            # Map feature indices to names, with safe handling if fewer names than features
            feature_names = {i: name for i, name in enumerate(self.feature_names)}
            importance_df['feature_name'] = importance_df['feature_idx'].map(
                lambda idx: feature_names.get(idx, f"Feature_{idx+1}") 
                if idx < len(feature_names) else f"Feature_{idx+1}"
            )
        
        return importance_df
    
    def _shap_importance(self, features, labels, num_display):
        """
        Calculate feature importance using SHAP.
        """
        try:
            # Create a simplified model wrapper for SHAP
            def model_predict(x):
                x_tensor = torch.tensor(x, dtype=torch.float32).to(self.device)

                with torch.no_grad():
                    # Handle different model output formats (with or without uncertainty)
                    output = self.model(x_tensor)

                    if isinstance(output, tuple):
                        logits = output[0]
                    else:
                        logits = output

                    # Ensure proper shape
                    if len(logits.shape) > 1 and logits.shape[1] == 1:
                        logits = logits.squeeze(-1)

                    # Return probabilities
                    probs = torch.sigmoid(logits).cpu().numpy()
                    return probs

            # Sample smaller subsets for background and test data
            max_background_samples = min(50, len(features))
            max_test_samples = min(50, len(features))

            # Create background dataset (use a subset for efficiency)
            background_data = features[:max_background_samples]

            # Create test dataset (can be same as background if limited data)
            test_data = features[:max_test_samples]

            # Create SHAP explainer and calculate values
            explainer = shap.KernelExplainer(model_predict, background_data)
            shap_values = explainer.shap_values(test_data, nsamples=50)

            # Handle different SHAP output formats
            if isinstance(shap_values, list):
                shap_values = shap_values[0]  # For binary classification

            # Ensure shap_values and test_data match in shape
            if len(shap_values) != len(test_data):
                print(f"Warning: SHAP values shape {shap_values.shape} doesn't match test data shape {test_data.shape}")
                # Use the smaller size
                min_size = min(len(shap_values), len(test_data))
                shap_values = shap_values[:min_size]
                test_data = test_data[:min_size]

            # Calculate mean absolute SHAP value for each feature
            feature_importance = np.abs(shap_values).mean(axis=0)

            # Create importance DataFrame
            importance_df = pd.DataFrame({
                'feature_idx': range(len(feature_importance)),
                'importance': feature_importance
            }).sort_values('importance', ascending=False).head(num_display).reset_index(drop=True)
            
            # Use the test_data and shap_values for visualization since they are guaranteed to match
            features_subset = test_data
            shap_values_subset = shap_values

            # Create feature names array with the right length
            feature_names_list = [
                self.feature_names[i] if i < len(self.feature_names) else f"Feature_{i+1}"
                for i in range(features_subset.shape[1])
            ]

            # Create SHAP summary plot
            plt.figure(figsize=(10, 8))
            shap.summary_plot(
                shap_values_subset,
                features_subset,
                show=False,
                feature_names=feature_names_list
            )
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, 'shap_summary.png'), dpi=300, bbox_inches='tight')
            plt.close()

            # Create SHAP bar plot
            plt.figure(figsize=(10, 10))
            shap.summary_plot(
                shap_values_subset,
                features_subset,
                plot_type="bar",
                show=False,
                feature_names=feature_names_list
            )
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, 'shap_bar.png'), dpi=300, bbox_inches='tight')
            plt.close()
            
            # Return DataFrame with sorted importance
            return importance_df
            
        except Exception as e:
            print(f"Error in SHAP calculation: {e}")
            # Fallback to simpler method
            return self._f_classif_importance(features, labels, num_display)
    
    def _permutation_importance(self, features, labels, num_display):
        """
        Calculate feature importance using permutation method.
        """
        try:
            from sklearn.inspection import permutation_importance
            
            # Create a simplified model wrapper for sklearn
            class ModelWrapper:
                def __init__(self, model, device):
                    self.model = model
                    self.device = device
                    self.model.eval()
                
                def predict_proba(self, x):
                    x_tensor = torch.tensor(x, dtype=torch.float32).to(self.device)
                    
                    with torch.no_grad():
                        output = self.model(x_tensor)
                        
                        if isinstance(output, tuple):
                            logits = output[0]
                        else:
                            logits = output
                        
                        if len(logits.shape) > 1 and logits.shape[1] == 1:
                            logits = logits.squeeze(-1)
                        
                        probs = torch.sigmoid(logits).cpu().numpy()
                        # Return in sklearn's expected format [1-p, p]
                        return np.column_stack([1-probs, probs])
            
            model_wrapper = ModelWrapper(self.model, self.device)
            
            # Calculate permutation importance
            result = permutation_importance(
                model_wrapper, features, labels,
                n_repeats=10, random_state=42, n_jobs=-1
            )
            
            # Create importance DataFrame
            importance_df = pd.DataFrame({
                'feature_idx': range(len(result.importances_mean)),
                'importance': result.importances_mean
            }).sort_values('importance', ascending=False).head(num_display).reset_index(drop=True)
            
            # Create permutation importance plot
            plt.figure(figsize=(12, 8))
            sorted_idx = importance_df['feature_idx'].values
            
            # Map indices to feature names
            feature_names = [
                self.feature_names[idx] if idx < len(self.feature_names) else f"Feature_{idx+1}"
                for idx in sorted_idx
            ]
            
            y_pos = np.arange(len(feature_names))
            plt.barh(y_pos, importance_df['importance'], align='center')
            plt.yticks(y_pos, feature_names)
            plt.xlabel('Permutation Importance')
            plt.title('Feature Importance (Permutation Method)')
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, 'permutation_importance.png'), dpi=300, bbox_inches='tight')
            plt.close()
            
            return importance_df
            
        except Exception as e:
            print(f"Error in permutation importance calculation: {e}")
            # Fallback
            return self._f_classif_importance(features, labels, num_display)
    
    def _mutual_info_importance(self, features, labels, num_display):
        """
        Calculate feature importance using mutual information.
        """
        try:
            # Calculate mutual information
            selector = SelectKBest(mutual_info_classif, k='all')
            selector.fit(features, labels)
            
            # Create importance DataFrame
            importance_df = pd.DataFrame({
                'feature_idx': range(len(selector.scores_)),
                'importance': selector.scores_
            }).sort_values('importance', ascending=False).head(num_display).reset_index(drop=True)
            
            # Create mutual info plot
            plt.figure(figsize=(12, 8))
            sorted_idx = importance_df['feature_idx'].values
            
            # Map indices to feature names
            feature_names = [
                self.feature_names[idx] if idx < len(self.feature_names) else f"Feature_{idx+1}"
                for idx in sorted_idx
            ]
            
            y_pos = np.arange(len(feature_names))
            plt.barh(y_pos, importance_df['importance'], align='center')
            plt.yticks(y_pos, feature_names)
            plt.xlabel('Mutual Information')
            plt.title('Feature Importance (Mutual Information)')
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, 'mutual_info_importance.png'), dpi=300, bbox_inches='tight')
            plt.close()
            
            return importance_df
            
        except Exception as e:
            print(f"Error in mutual information calculation: {e}")
            # Fallback
            return pd.DataFrame({
                'feature_idx': range(min(num_display, features.shape[1])),
                'importance': np.ones(min(num_display, features.shape[1]))
            })
    
    def _f_classif_importance(self, features, labels, num_display):
        """
        Calculate feature importance using F-test.
        """
        try:
            # Calculate F-test scores
            selector = SelectKBest(f_classif, k='all')
            selector.fit(features, labels)
            
            # Create importance DataFrame
            importance_df = pd.DataFrame({
                'feature_idx': range(len(selector.scores_)),
                'importance': selector.scores_
            }).sort_values('importance', ascending=False).head(num_display).reset_index(drop=True)
            
            # Create F-test plot
            plt.figure(figsize=(12, 8))
            sorted_idx = importance_df['feature_idx'].values
            
            # Map indices to feature names
            feature_names = [
                self.feature_names[idx] if idx < len(self.feature_names) else f"Feature_{idx+1}"
                for idx in sorted_idx
            ]
            
            y_pos = np.arange(len(feature_names))
            plt.barh(y_pos, importance_df['importance'], align='center')
            plt.yticks(y_pos, feature_names)
            plt.xlabel('F-Score')
            plt.title('Feature Importance (F-test)')
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, 'f_test_importance.png'), dpi=300, bbox_inches='tight')
            plt.close()
            
            return importance_df
            
        except Exception as e:
            print(f"Error in F-test calculation: {e}")
            # Fallback
            return pd.DataFrame({
                'feature_idx': range(min(num_display, features.shape[1])),
                'importance': np.ones(min(num_display, features.shape[1]))
            })
    
    def _gradient_importance(self, features, labels, num_display):
        """
        Calculate feature importance using gradient-based method.
        """
        try:
            # Convert to tensor
            x_tensor = torch.tensor(features, dtype=torch.float32, requires_grad=True).to(self.device)
            y_tensor = torch.tensor(labels, dtype=torch.float32).to(self.device)
            
            # Set model to eval mode
            self.model.eval()
            
            # Forward pass with gradient tracking
            output = self.model(x_tensor)
            
            if isinstance(output, tuple):
                logits = output[0]
            else:
                logits = output
            
            if len(logits.shape) > 1 and logits.shape[1] == 1:
                logits = logits.squeeze(-1)
            
            # Calculate loss
            criterion = torch.nn.BCEWithLogitsLoss()
            loss = criterion(logits, y_tensor)
            
            # Calculate gradients
            loss.backward()
            
            # Get gradients w.r.t input
            gradients = x_tensor.grad.abs().mean(dim=0).cpu().numpy()
            
            # Create importance DataFrame
            importance_df = pd.DataFrame({
                'feature_idx': range(len(gradients)),
                'importance': gradients
            }).sort_values('importance', ascending=False).head(num_display).reset_index(drop=True)
            
            # Create gradient importance plot
            plt.figure(figsize=(12, 8))
            sorted_idx = importance_df['feature_idx'].values
            
            # Map indices to feature names
            feature_names = [
                self.feature_names[idx] if idx < len(self.feature_names) else f"Feature_{idx+1}"
                for idx in sorted_idx
            ]
            
            y_pos = np.arange(len(feature_names))
            plt.barh(y_pos, importance_df['importance'], align='center')
            plt.yticks(y_pos, feature_names)
            plt.xlabel('Gradient Magnitude')
            plt.title('Feature Importance (Gradient-based)')
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, 'gradient_importance.png'), dpi=300, bbox_inches='tight')
            plt.close()
            
            return importance_df
            
        except Exception as e:
            print(f"Error in gradient importance calculation: {e}")
            # Fallback
            return self._f_classif_importance(features, labels, num_display)
    
    def _weight_importance(self, num_display):
        """
        Calculate feature importance based on first layer weights.
        Only works for models with a linear first layer.
        """
        try:
            # Find the first linear layer
            first_linear = None
            
            # Check if the model has an adapter layer
            if hasattr(self.model, 'adapter'):
                for module in self.model.adapter:
                    if isinstance(module, torch.nn.Linear):
                        first_linear = module
                        break
            
            # If not found in adapter, check model's modules
            if first_linear is None:
                for name, module in self.model.named_modules():
                    if isinstance(module, torch.nn.Linear):
                        first_linear = module
                        break
            
            if first_linear is None:
                raise ValueError("No linear layer found in the model")
            
            # Get weights
            weights = first_linear.weight.data.abs().mean(dim=0).cpu().numpy()
            
            # Create importance DataFrame
            importance_df = pd.DataFrame({
                'feature_idx': range(len(weights)),
                'importance': weights
            }).sort_values('importance', ascending=False).head(num_display).reset_index(drop=True)
            
            # Create weight importance plot
            plt.figure(figsize=(12, 8))
            sorted_idx = importance_df['feature_idx'].values
            
            # Map indices to feature names
            feature_names = [
                self.feature_names[idx] if idx < len(self.feature_names) else f"Feature_{idx+1}"
                for idx in sorted_idx
            ]
            
            y_pos = np.arange(len(feature_names))
            plt.barh(y_pos, importance_df['importance'], align='center')
            plt.yticks(y_pos, feature_names)
            plt.xlabel('Weight Magnitude')
            plt.title('Feature Importance (Weight-based)')
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, 'weight_importance.png'), dpi=300, bbox_inches='tight')
            plt.close()
            
            return importance_df
            
        except Exception as e:
            print(f"Error in weight importance calculation: {e}")
            # Return empty DataFrame
            return pd.DataFrame(columns=['feature_idx', 'importance'])
    
    def feature_correlation_analysis(self):
        """
        Analyze feature correlations and create correlation heatmap.
        """
        # Get training data for correlation analysis
        train_loader = self.dataloaders.get('train', next(iter(self.dataloaders.values())))
        
        # Extract feature names if not provided
        self._extract_feature_names(train_loader)
        
        # Collect features and labels
        features, labels = self._collect_data(train_loader)
        
        if len(features) == 0:
            print("No data available for correlation analysis")
            return
        
        # Create correlation matrix
        corr_matrix = np.corrcoef(features, rowvar=False)
        
        # Create a DataFrame with feature names for better visualization
        num_features = min(corr_matrix.shape[0], len(self.feature_names))
        corr_df = pd.DataFrame(
            corr_matrix[:num_features, :num_features],
            index=self.feature_names[:num_features],
            columns=self.feature_names[:num_features]
        )
        
        # Plot correlation heatmap
        plt.figure(figsize=(14, 12))
        mask = np.triu(np.ones_like(corr_df.values, dtype=bool))
        sns.heatmap(corr_df, mask=mask, cmap='coolwarm', center=0,
                   square=True, linewidths=.5, annot=False, fmt='.2f')
        plt.title('Feature Correlation Heatmap')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'correlation_heatmap.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # Save correlation matrix to CSV
        corr_df.to_csv(os.path.join(self.output_dir, 'correlation_matrix.csv'))
        
        # Calculate feature-to-target correlation
        target_corr = np.zeros(features.shape[1])
        for i in range(features.shape[1]):
            target_corr[i] = np.corrcoef(features[:, i], labels)[0, 1]
        
        # Create target correlation DataFrame
        target_corr_df = pd.DataFrame({
            'feature': self.feature_names[:len(target_corr)] if len(self.feature_names) > 0 
                      else [f"Feature_{i+1}" for i in range(len(target_corr))],
            'correlation': target_corr
        }).sort_values('correlation', key=abs, ascending=False)
        
        # Plot target correlation
        plt.figure(figsize=(12, 8))
        n_display = min(20, len(target_corr_df))
        plot_df = target_corr_df.head(n_display)
        
        sns.barplot(x='correlation', y='feature', data=plot_df, 
                   palette='coolwarm', orient='h')
        plt.axvline(x=0, color='black', linestyle='-', alpha=0.3)
        plt.title('Feature-to-Target Correlation')
        plt.xlabel('Correlation Coefficient')
        plt.ylabel('Feature')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'target_correlation.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # Save target correlation to CSV
        target_corr_df.to_csv(os.path.join(self.output_dir, 'target_correlation.csv'), index=False)
        
        return target_corr_df
    
    def pca_analysis(self, n_components=2):
        """
        Perform PCA analysis on features.
        """
        # Get training data for PCA
        train_loader = self.dataloaders.get('train', next(iter(self.dataloaders.values())))
        
        # Extract feature names if not provided
        self._extract_feature_names(train_loader)
        
        # Collect features and labels
        features, labels = self._collect_data(train_loader)
        
        if len(features) == 0:
            print("No data available for PCA analysis")
            return
        
        # Standardize features
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        
        # Perform PCA
        pca = PCA(n_components=min(n_components, features.shape[1]))
        pca_result = pca.fit_transform(features_scaled)
        
        # Create PCA visualization
        plt.figure(figsize=(10, 8))
        plt.scatter(pca_result[:, 0], pca_result[:, 1], c=labels, 
                   cmap='coolwarm', s=50, alpha=0.7)
        plt.colorbar(label='Target')
        plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
        plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
        plt.title('PCA of Features')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'pca_visualization.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # Plot explained variance
        plt.figure(figsize=(10, 6))
        plt.plot(np.cumsum(pca.explained_variance_ratio_), marker='o')
        plt.axhline(y=0.9, color='r', linestyle='--', alpha=0.5, label='90% Explained Variance')
        plt.xlabel('Number of Components')
        plt.ylabel('Cumulative Explained Variance')
        plt.title('PCA Explained Variance')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'pca_explained_variance.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # Analyze feature contributions to principal components
        if len(self.feature_names) > 0:
            components_df = pd.DataFrame(
                pca.components_.T,
                columns=[f'PC{i+1}' for i in range(pca.components_.shape[0])],
                index=self.feature_names[:pca.components_.shape[1]]
            )
            
            # Save PCA components to CSV
            components_df.to_csv(os.path.join(self.output_dir, 'pca_components.csv'))
            
            # Plot top feature contributions for first PC
            plt.figure(figsize=(12, 8))
            loadings = pd.DataFrame({
                'feature': self.feature_names[:len(pca.components_[0])] 
                          if len(self.feature_names) >= len(pca.components_[0])
                          else [f"Feature_{i+1}" for i in range(len(pca.components_[0]))],
                'loading': pca.components_[0]
            })
            loadings = loadings.sort_values('loading', key=abs, ascending=False).head(20)
            
            sns.barplot(x='loading', y='feature', data=loadings, 
                       palette='coolwarm', orient='h')
            plt.axvline(x=0, color='black', linestyle='-', alpha=0.3)
            plt.title('Feature Contributions to First Principal Component')
            plt.xlabel('Loading')
            plt.ylabel('Feature')
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, 'pca_feature_loadings.png'), dpi=300, bbox_inches='tight')
            plt.close()
    
    def run_complete_analysis(self):
        """
        Run a complete feature analysis with all methods.
        """
        # Ensure output directory exists
        os.makedirs(self.output_dir, exist_ok=True)
        
        print("Running feature importance analysis...")
        # Run all importance methods
        shap_df = self.analyze_feature_importance(method='shap')
        perm_df = self.analyze_feature_importance(method='permutation')
        mutual_df = self.analyze_feature_importance(method='mutual_info')
        
        print("Running correlation analysis...")
        # Run correlation analysis
        self.feature_correlation_analysis()
        
        print("Running PCA analysis...")
        # Run PCA analysis
        self.pca_analysis()
        
        # Combine results and get consensus importance
        all_results = []
        
        if not shap_df.empty:
            shap_df = shap_df.rename(columns={'importance': 'shap_importance'})
            all_results.append(shap_df)
            
        if not perm_df.empty:
            perm_df = perm_df.rename(columns={'importance': 'permutation_importance'})
            all_results.append(perm_df)
            
        if not mutual_df.empty:
            mutual_df = mutual_df.rename(columns={'importance': 'mutual_info_importance'})
            all_results.append(mutual_df)
        
        # Create consensus ranking if we have results
        if all_results:
            # Start with the first method's results
            consensus_df = all_results[0][['feature_idx', 'feature_name']].copy()
            
            # Add each method's importance score
            for df in all_results:
                # Get the importance column name
                importance_col = [col for col in df.columns if 'importance' in col][0]
                
                # Merge on feature_idx
                consensus_df = consensus_df.merge(
                    df[['feature_idx', importance_col]], 
                    on='feature_idx', how='left'
                )
            
            # Calculate average rank across methods
            rank_columns = []
            for df in all_results:
                importance_col = [col for col in df.columns if 'importance' in col][0]
                rank_col = f"{importance_col.split('_')[0]}_rank"
                consensus_df[rank_col] = consensus_df[importance_col].rank(ascending=False, method='min')
                rank_columns.append(rank_col)
            
            # Calculate average rank and sort
            consensus_df['avg_rank'] = consensus_df[rank_columns].mean(axis=1)
            consensus_df = consensus_df.sort_values('avg_rank').reset_index(drop=True)
            
            # Save consensus results
            consensus_df.to_csv(os.path.join(self.output_dir, 'feature_importance_consensus.csv'), index=False)
            
            # Create consensus visualization
            plt.figure(figsize=(12, 10))
            top_features = consensus_df.head(20)
            
            plt.barh(range(len(top_features)), top_features['avg_rank'], align='center')
            plt.yticks(range(len(top_features)), top_features['feature_name'])
            plt.xlabel('Average Rank (lower is more important)')
            plt.title('Feature Importance Consensus Ranking')
            plt.gca().invert_xaxis()  # Lower rank (more important) on right
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, 'consensus_importance.png'), dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"Complete feature analysis completed. Results saved to {self.output_dir}")
            return consensus_df
        else:
            print("Could not create consensus ranking - no valid importance results")
            return None


# Example usage:
# model = YourModel()
# train_loader = YourTrainDataloader()
# val_loader = YourValDataloader()
# feature_names = ["Age", "PSA_1M", "PSA_3M", "PSA_6M", "PSA_1Y", ...]  # Names for all features

# analyzer = FeatureAnalysis(
#     model=model,
#     dataloaders={'train': train_loader, 'val': val_loader},
#     feature_names=feature_names,
#     output_dir='./feature_analysis'
# )
# analyzer.run_complete_analysis()