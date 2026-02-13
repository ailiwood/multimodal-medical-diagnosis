import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd
from tqdm import tqdm
from captum.attr import IntegratedGradients, Occlusion, DeepLift
import seaborn as sns

from dataloader.temporal_dataloader import create_temporal_dataloaders
from models.temporal_mri_model import TemporalCRPCModel


class MRIImportanceAnalyzer:
    """
    Tool for analyzing the importance of different MRI time points and regions
    in predictions using attribution methods.
    """
    
    def __init__(self, model, device, config):
        """
        Initialize the analyzer.
        
        Args:
            model: Trained model
            device: Torch device
            config: Configuration dictionary
        """
        self.model = model
        self.device = device
        self.config = config
        self.model.to(device)
        self.model.eval()
        
        # Initialize attribution methods
        self.integrated_gradients = IntegratedGradients(self.forward_wrapper)
        self.occlusion = Occlusion(self.forward_wrapper)
        self.deeplift = DeepLift(self.forward_wrapper)
    
    def forward_wrapper(self, x):
        """
        Wrapper for model forward pass to work with attribution methods.
        
        Args:
            x: MRI tensor [batch_size, n_time_points, num_slices, H, W]
            
        Returns:
            Model output (logits or probabilities)
        """
        # Need to create dummy data for other inputs
        batch_size = x.size(0)
        
        # Create dummy clinical features
        dummy_clinical = torch.zeros((batch_size, self.model.actual_input_dim), 
                                    device=self.device)
        
        # Create dummy text data
        dummy_text_ids = torch.zeros((batch_size, 1), dtype=torch.long, 
                                    device=self.device)
        dummy_text_mask = torch.zeros((batch_size, 1), dtype=torch.long, 
                                     device=self.device)
        
        # Create flags for MRI data
        flags = torch.zeros((batch_size, x.size(1)), device=self.device)
        
        # Create dummy categories and months
        categories = torch.zeros((batch_size, x.size(1)), dtype=torch.long, 
                                device=self.device)
        months = torch.zeros((batch_size, x.size(1)), device=self.device)
        
        # Create MRI data tuple
        mri_data = (x, flags, categories, months)
        
        # Forward pass
        with torch.no_grad():
            outputs = self.model(dummy_clinical, mri_data, dummy_text_ids, dummy_text_mask)
            
            # Handle different output types
            if isinstance(outputs, tuple):
                logits = outputs[0]
            else:
                logits = outputs
            
            return torch.sigmoid(logits)
    
    def analyze_time_points(self, data_loader, output_dir, method='integrated_gradients', 
                           num_samples=20):
        """
        Analyze the importance of different MRI time points.
        
        Args:
            data_loader: DataLoader for samples to analyze
            output_dir: Directory to save visualizations
            method: Attribution method to use
            num_samples: Number of samples to analyze
            
        Returns:
            DataFrame with time point importance scores
        """
        # Make sure output directory exists
        os.makedirs(output_dir, exist_ok=True)
        
        # Initialize storage for importance scores
        time_importance = {tp: [] for tp in self.config["mri_time_points"]}
        patient_ids = []
        
        # Select attribution method
        if method == 'integrated_gradients':
            attr_method = self.integrated_gradients
        elif method == 'occlusion':
            attr_method = self.occlusion
        elif method == 'deeplift':
            attr_method = self.deeplift
        else:
            raise ValueError(f"Unknown attribution method: {method}")
        
        # Process samples
        samples_processed = 0
        
        for batch in tqdm(data_loader, desc="Analyzing MRI time points"):
            if samples_processed >= num_samples:
                break
                
            # Unpack batch
            _, _, _, mri_images, mri_flags, _, _, labels = batch
            
            # Move to device
            mri_images = mri_images.to(self.device)
            mri_flags = mri_flags.to(self.device)
            labels = labels.to(self.device)
            
            # Process each sample in batch
            for i in range(min(mri_images.size(0), num_samples - samples_processed)):
                sample_img = mri_images[i:i+1]
                sample_flags = mri_flags[i:i+1]
                
                # Skip samples with missing MRI data
                if sample_flags.sum() == sample_flags.numel():
                    continue
                
                # Get importance attributions
                if method == 'occlusion':
                    # For occlusion, we need to specify sliding window parameters
                    attributions = attr_method.attribute(
                        sample_img,
                        sliding_window_shapes=(1, 1, 10, 10),  # (time, slice, height, width)
                        strides=(1, 1, 10, 10),
                        target=0  # Target class (CRPC=1)
                    )
                else:
                    attributions = attr_method.attribute(
                        sample_img,
                        target=0  # Target class (CRPC=1)
                    )
                
                # Calculate importance per time point
                for t, tp in enumerate(self.config["mri_time_points"]):
                    if t < attributions.size(1):  # Check if this time point exists in attribution
                        # Calculate mean absolute attribution across all slices
                        tp_attr = attributions[0, t].abs().mean().item()
                        time_importance[tp].append(tp_attr)
                    else:
                        time_importance[tp].append(0.0)
                
                patient_ids.append(f"Patient_{samples_processed}")
                samples_processed += 1
                
                # Visualize this sample's attributions if it's one of the first few
                if samples_processed <= 5:
                    self._visualize_attributions(attributions[0], 
                                              f"sample_{samples_processed}", 
                                              output_dir)
        
        # Create DataFrame with time point importance scores
        importance_df = pd.DataFrame(time_importance)
        importance_df['patient_id'] = patient_ids
        
        # Calculate average importance across patients
        avg_importance = importance_df.drop('patient_id', axis=1).mean()
        
        # Create bar plot of average importance
        plt.figure(figsize=(10, 6))
        sns.barplot(x=avg_importance.index, y=avg_importance.values)
        plt.title(f"Average MRI Time Point Importance ({method})")
        plt.xlabel("Time Point")
        plt.ylabel("Attribution Magnitude")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"time_point_importance_{method}.png"))
        plt.close()
        
        # Save importance data
        importance_df.to_csv(os.path.join(output_dir, f"time_point_importance_{method}.csv"), 
                            index=False)
        
        return importance_df
    
    def analyze_spatial_regions(self, data_loader, output_dir, method='integrated_gradients',
                               time_point_idx=0, num_samples=10):
        """
        Analyze the importance of different spatial regions within MRI scans.
        
        Args:
            data_loader: DataLoader for samples to analyze
            output_dir: Directory to save visualizations
            method: Attribution method to use
            time_point_idx: Index of time point to analyze
            num_samples: Number of samples to analyze
        """
        # Make sure output directory exists
        spatial_dir = os.path.join(output_dir, "spatial_analysis")
        os.makedirs(spatial_dir, exist_ok=True)
        
        # Select attribution method
        if method == 'integrated_gradients':
            attr_method = self.integrated_gradients
        elif method == 'occlusion':
            attr_method = self.occlusion
        elif method == 'deeplift':
            attr_method = self.deeplift
        else:
            raise ValueError(f"Unknown attribution method: {method}")
        
        # Process samples
        samples_processed = 0
        avg_attribution_map = None
        
        for batch in tqdm(data_loader, desc="Analyzing spatial regions"):
            if samples_processed >= num_samples:
                break
                
            # Unpack batch
            _, _, _, mri_images, mri_flags, _, _, labels = batch
            
            # Move to device
            mri_images = mri_images.to(self.device)
            mri_flags = mri_flags.to(self.device)
            labels = labels.to(self.device)
            
            # Process each sample in batch
            for i in range(min(mri_images.size(0), num_samples - samples_processed)):
                # Check if this sample has the time point we're interested in
                if time_point_idx >= mri_images.size(1) or mri_flags[i, time_point_idx] == 1:
                    continue
                
                # Get this sample with just the time point of interest
                sample_img = mri_images[i:i+1].clone()
                
                # Zero out other time points to focus attribution on this one
                for t in range(sample_img.size(1)):
                    if t != time_point_idx:
                        sample_img[:, t] = 0
                
                # Get importance attributions
                if method == 'occlusion':
                    attributions = attr_method.attribute(
                        sample_img,
                        sliding_window_shapes=(1, 1, 10, 10),
                        strides=(1, 1, 10, 10),
                        target=0
                    )
                else:
                    attributions = attr_method.attribute(
                        sample_img,
                        target=0
                    )
                
                # Get attributions for middle slice (most informative)
                mid_slice = min(attributions.size(2) // 2, attributions.size(2) - 1)
                attr_map = attributions[0, time_point_idx, mid_slice].abs().detach().cpu().numpy()
                
                # Add to average map
                if avg_attribution_map is None:
                    avg_attribution_map = attr_map
                else:
                    avg_attribution_map += attr_map
                
                # Visualize individual sample
                self._visualize_spatial_attribution(
                    mri_images[i, time_point_idx, mid_slice].detach().cpu().numpy(),
                    attr_map,
                    f"patient_{samples_processed}_tp_{self.config['mri_time_points'][time_point_idx]}",
                    spatial_dir
                )
                
                samples_processed += 1
        
        # Create and save average attribution map
        if avg_attribution_map is not None and samples_processed > 0:
            avg_attribution_map /= samples_processed
            
            plt.figure(figsize=(10, 10))
            plt.imshow(avg_attribution_map, cmap='jet')
            plt.colorbar(label='Attribution Magnitude')
            plt.title(f"Average Spatial Attribution for {self.config['mri_time_points'][time_point_idx]}")
            plt.axis('off')
            plt.tight_layout()
            plt.savefig(os.path.join(spatial_dir, f"avg_spatial_attr_tp_{time_point_idx}_{method}.png"))
            plt.close()
    
    def _visualize_attributions(self, attributions, sample_name, output_dir):
        """
        Visualize attributions across time points and slices.
        
        Args:
            attributions: Tensor of attributions [n_time_points, num_slices, H, W]
            sample_name: Name for the visualization file
            output_dir: Directory to save the visualization
        """
        n_time_points = attributions.size(0)
        
        # For visualization, use the middle slice of each time point
        mid_slice = min(attributions.size(1) // 2, attributions.size(1) - 1)
        
        # Create a figure with n_time_points subplots
        fig, axes = plt.subplots(1, n_time_points, figsize=(5 * n_time_points, 5))
        
        # Convert to single axis if only one time point
        if n_time_points == 1:
            axes = [axes]
        
        # Plot each time point's attribution
        for t in range(n_time_points):
            if t < len(self.config["mri_time_points"]):
                time_name = self.config["mri_time_points"][t]
            else:
                time_name = f"Time {t}"
                
            # Get absolute attributions for better visualization
            attr_map = attributions[t, mid_slice].abs().detach().cpu().numpy()
            
            # Plot on the corresponding axis
            im = axes[t].imshow(attr_map, cmap='jet')
            axes[t].set_title(f"{time_name}")
            axes[t].axis('off')
        
        # Add colorbar
        fig.colorbar(im, ax=axes, label='Attribution Magnitude', fraction=0.046, pad=0.04)
        
        # Set overall title
        fig.suptitle(f"Attribution Visualization for {sample_name}", fontsize=16)
        
        # Save the visualization
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"attr_vis_{sample_name}.png"))
        plt.close()
    
    def _visualize_spatial_attribution(self, mri_image, attr_map, sample_name, output_dir):
        """
        Visualize spatial attribution as a heatmap overlaid on the MRI image.
        
        Args:
            mri_image: Original MRI image [H, W]
            attr_map: Attribution map [H, W]
            sample_name: Name for the visualization file
            output_dir: Directory to save the visualization
        """
        plt.figure(figsize=(15, 5))
        
        # Plot original image
        plt.subplot(1, 3, 1)
        plt.imshow(mri_image, cmap='gray')
        plt.title("Original MRI")
        plt.axis('off')
        
        # Plot attribution map
        plt.subplot(1, 3, 2)
        plt.imshow(attr_map, cmap='jet')
        plt.colorbar(label='Attribution Magnitude')
        plt.title("Attribution Map")
        plt.axis('off')
        
        # Plot overlay
        plt.subplot(1, 3, 3)
        plt.imshow(mri_image, cmap='gray')
        plt.imshow(attr_map, cmap='jet', alpha=0.6)
        plt.title("Overlay")
        plt.axis('off')
        
        # Save the visualization
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"spatial_attr_{sample_name}.png"))
        plt.close()


def main(args):
    """
    Main function to run MRI importance analysis.
    
    Args:
        args: Command line arguments
    """
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Override with command line args
    if args.mri_dir:
        config["mri_dir"] = args.mri_dir
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create data loader for analysis
    _, val_loader = create_temporal_dataloaders(
        csv_file=config["data_path"],
        mri_base_dir=config["mri_dir"],
        batch_size=4,  # Smaller batch size for analysis
        num_workers=config["num_workers"],
        split_ratio=0.8,
        seed=config["seed"],
        include_mri=True,
        time_points=config["mri_time_points"],
        image_size=config["mri_image_size"],
        num_slices=config["mri_num_slices"],
        include_text=config["use_text"],
        text_columns=config["text_columns"],
        bert_model_path=config["bert_model_path"],
        text_max_length=config["text_max_length"],
        use_smote=False
    )
    
    # Get feature dimension from first batch
    sample_batch = next(iter(val_loader))
    actual_feature_dim = sample_batch[0].shape[1]
    
    # Load model
    model = TemporalCRPCModel(
        actual_input_dim=actual_feature_dim,
        target_input_dim=config["input_dim"],
        hidden_dims=config["hidden_dims"],
        dropout=config["dropout"],
        n_heads=config.get("n_heads", 8),
        use_uncertainty=config.get("use_uncertainty", True),
        use_transformers=config.get("use_transformers", True),
        n_transformer_layers=config.get("n_transformer_layers", 4),
        use_clinical_features=config.get("use_clinical_features", True),
        time_points=config.get("time_points", ["1M", "3M", "6M", "1Y"]),
        use_psa_dynamics=config.get("use_psa_dynamics", True),
        use_time_embedding=config.get("use_time_embedding", True),
        use_mri=True,
        mri_output_dim=config["mri_output_dim"],
        mri_time_points=len(config["mri_time_points"]),
        mri_num_slices=config["mri_num_slices"],
        mri_base_filters=config["mri_base_filters"],
        mri_use_attention=config["mri_use_attention"],
        mri_temporal_fusion=args.temporal_fusion,
        mri_spatial_attention=True,
        use_text=config["use_text"],
        text_embedding_dim=config["text_embedding_dim"],
        freeze_bert=config.get("freeze_bert", True)
    )
    
    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded model from checkpoint at epoch {checkpoint['epoch']}")
    
    # Create analyzer
    analyzer = MRIImportanceAnalyzer(model, device, config)
    
    # Analyze time points
    print("Analyzing time point importance...")
    time_importance = analyzer.analyze_time_points(
        val_loader,
        args.output_dir,
        method=args.method,
        num_samples=args.num_samples
    )
    
    # Analyze spatial regions for each time point
    print("Analyzing spatial regions...")
    for i, tp in enumerate(config["mri_time_points"]):
        print(f"Analyzing spatial regions for time point {tp}...")
        analyzer.analyze_spatial_regions(
            val_loader,
            args.output_dir,
            method=args.method,
            time_point_idx=i,
            num_samples=args.num_samples // 2  # Fewer samples for spatial analysis
        )
    
    print(f"Analysis complete. Results saved to {args.output_dir}")


if __name__ == "__main__":
    import argparse
    import yaml
    
    parser = argparse.ArgumentParser(description="MRI Importance Analysis")
    parser.add_argument("--config", default="config.yaml", type=str, help="Path to config file")
    parser.add_argument("--checkpoint", required=True, type=str, help="Path to model checkpoint")
    parser.add_argument("--mri_dir", default="/home/a/下载/核磁数据", type=str, help="Path to MRI data directory")
    parser.add_argument("--output_dir", default="./analysis_results", type=str, help="Directory to save results")
    parser.add_argument("--method", default="integrated_gradients", choices=["integrated_gradients", "occlusion", "deeplift"], 
                       help="Attribution method to use")
    parser.add_argument("--temporal_fusion", default="transformer", choices=["recurrent", "transformer", "attention"],
                       help="Temporal fusion method used in the model")
    parser.add_argument("--num_samples", type=int, default=20, help="Number of samples to analyze")
    
    args = parser.parse_args()
    main(args)