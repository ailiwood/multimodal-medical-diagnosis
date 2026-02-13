# /home/a/PycharmProjects/crpc/main.py
# main.py
import argparse
import os
import yaml
import torch

# Set environment variable to disable tokenizers parallelism warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from dataloader.dataloader import create_dataloaders
from dataloader.temporal_dataloader import create_temporal_dataloaders
from dataloader.dataset_crpc import CRPCDataset
from models.model import CRPCModel
from models.temporal_mri_model import TemporalCRPCModel
from models.blocks.enhanced_volumetric_mri import EnhancedVolumetricMRIBlock
from models.blocks.integration import EnhancedTemporalMRIBlock
from engine.trainer import Trainer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml", type=str, help="Path to config file.")
    parser.add_argument("--mri_dir", default="/home/a/下载/核磁数据", type=str, help="Path to MRI data directory.")
    parser.add_argument("--use_mri", action="store_true", help="Whether to use MRI modality.")
    parser.add_argument("--use_text", action="store_true", help="Whether to use text modality.")
    parser.add_argument("--use_smote", action="store_true", help="Whether to use SMOTE for class balancing.")
    parser.add_argument("--use_enhanced_mri", action="store_true", help="Whether to use enhanced 3D MRI processing.")
    parser.add_argument("--use_temporal", action="store_true", help="Whether to use the temporal model architecture.")
    parser.add_argument("--mri_mode", type=str, default="hybrid",
                      choices=["original_only", "enhanced_only", "hybrid", "ensemble"],
                      help="MRI processing mode for integration.")
    parser.add_argument("--use_roi", action="store_true", help="Whether to use ROI extraction.")
    parser.add_argument("--use_patches", action="store_true", help="Whether to use adaptive patches.")
    parser.add_argument("--use_quality", action="store_true", help="Whether to use quality assessment.")
    # SOTA improvements arguments
    parser.add_argument("--use_feature_importance", action="store_true", help="Enable feature importance weighting.")
    parser.add_argument("--use_calibration", action="store_true", help="Enable confidence calibration.")
    parser.add_argument("--use_hard_case_detection", action="store_true", help="Enable hard case detection.")
    parser.add_argument("--use_asymmetric_focal_loss", action="store_true", help="Enable asymmetric focal loss.")
    parser.add_argument("--use_cross_modal_attention", action="store_true", help="Enable cross-modal attention for multimodal integration.")
    # Radiomics features
    parser.add_argument("--use_radiomics", action="store_true", help="Enable radiomics feature extraction.")
    return parser.parse_args()


def main():
    args = parse_args()

    # Load config with error handling
    try:
        with open(args.config, "r") as f:
            config = yaml.safe_load(f)
    except Exception as e:
        print(f"Error loading config file: {e}")
        return

    # Override config with command line arguments
    if args.mri_dir:
        config["mri_dir"] = args.mri_dir
    if args.use_mri:
        config["use_mri"] = True
    if args.use_text:
        config["use_text"] = True
    if args.use_enhanced_mri:
        config["use_enhanced_mri"] = True
    if args.mri_mode:
        config["mri_mode"] = args.mri_mode
    if args.use_roi:
        config["use_roi"] = True
    if args.use_patches:
        config["use_patches"] = True
    if args.use_quality:
        config["use_quality"] = True

    # SOTA improvements
    if args.use_feature_importance:
        config["use_feature_importance"] = True
    if args.use_calibration:
        config["use_calibration"] = True
    if args.use_hard_case_detection:
        config["use_hard_case_detection"] = True
    if args.use_asymmetric_focal_loss:
        config["use_asymmetric_focal_loss"] = True
    if args.use_cross_modal_attention:
        config["use_cross_modal_attention"] = True
    if args.use_radiomics:
        config["use_radiomics"] = True

    # Check if use_temporal is set in config or via args
    use_temporal = args.use_temporal
    if not use_temporal and "use_temporal" in config:
        use_temporal = config["use_temporal"]

    # Set default text columns if not defined
    if "text_columns" not in config or not config["text_columns"]:
        config["text_columns"] = ["病理-病理类型", "病理-肉眼所见", "病理-检查结论", "T", "N", "M", "P63", "P504S",
                                  "CK5/6"]

    # Print configuration information
    print("[INFO] Configuration:")
    print(f"[INFO] Using {'enhanced' if config.get('use_enhanced_mri', False) else 'standard'} MRI processing")
    print(f"[INFO] Using {'temporal' if use_temporal else 'standard'} model architecture")

    # Print SOTA improvement configuration
    if config.get("use_feature_importance", False):
        print("[INFO] SOTA improvement: Feature importance weighting enabled")
    if config.get("use_calibration", False):
        print("[INFO] SOTA improvement: Confidence calibration enabled")
    if config.get("use_hard_case_detection", False):
        print("[INFO] SOTA improvement: Hard case detection enabled")
    if config.get("use_asymmetric_focal_loss", False):
        print("[INFO] SOTA improvement: Enhanced asymmetric focal loss enabled")
    if config.get("use_cross_modal_attention", False):
        print("[INFO] SOTA improvement: Cross-modal attention integration enabled")
    if config.get("use_radiomics", False):
        print("[INFO] SOTA improvement: Radiomics feature extraction enabled")
    if config.get("use_model_ensembling", False):
        print("[INFO] SOTA improvement: Model ensembling enabled")
    if config.get("use_dynamic_threshold", False):
        print("[INFO] SOTA improvement: Dynamic threshold optimization enabled")

    if config["use_mri"]:
        print(f"[INFO] MRI modality enabled, loading data from {config['mri_dir']}")
    else:
        print("[INFO] MRI modality disabled")

    # Set up time point mapping for enhanced MRI handling (if using temporal model)
    time_point_mapping = None
    if use_temporal:
        time_point_mapping = {
            "S": {"category": 0, "months": 0, "aliases": ["S", "surgery", "sx"]},
            "1M": {"category": 1, "months": 1, "aliases": ["1M", "M1"]},
            "3M": {"category": 2, "months": 3, "aliases": ["3M", "M3"]},
            "6M": {"category": 3, "months": 6, "aliases": ["6M", "M6"]},
            "1Y": {"category": 4, "months": 12, "aliases": ["1Y", "Y1", "12M"]},
        }

        # Add special M-prefixed folders as aliases
        for i in range(5000000, 7000000):
            folder_name = f"M{i}"
            time_point_mapping[folder_name] = {
                "category": 5,
                "months": 6,  # Default to 6 months
                "aliases": [folder_name]
            }

    # Set device for model
    device = torch.device("cuda" if torch.cuda.is_available() and not config.get("use_cpu", False) else "cpu")
    print(f"[INFO] Using device: {device}")

    # Create standard or temporal dataloaders based on configuration
    if use_temporal:
        # Use temporal dataloaders
        train_loader, val_loader = create_temporal_dataloaders(
            csv_file=config["data_path"],
            mri_base_dir=config["mri_dir"] if config["use_mri"] else None,
            batch_size=config["batch_size"],
            num_workers=config["num_workers"],
            split_ratio=0.8,
            seed=config["seed"],
            include_mri=config["use_mri"],
            time_points=config["mri_time_points"],
            image_size=config["mri_image_size"],
            num_slices=config["mri_num_slices"],
            include_text=config["use_text"],
            text_columns=config["text_columns"],
            bert_model_path=config["bert_model_path"],
            text_max_length=config["text_max_length"],
            use_smote=config.get("use_smote", True),
            min_slices_required=config.get("min_slices_required", 3),
            time_point_mapping=time_point_mapping,
            use_time_value_detection=config.get("use_time_value_detection", True),
            clinical_time_columns=config.get("clinical_time_columns", ["PSA", "TPSA", "FPSA"]),
            handle_missing_with_special_value=config.get("handle_missing_with_special_value", True),
            stratify_split=config.get("stratify_split", True)
        )

        # Get feature dimension from first batch
        sample_batch = next(iter(train_loader))
        actual_feature_dim = sample_batch[0].shape[1]
    else:
        # We instantiate a temporary dataset to detect how many numeric cols we have
        temp_dataset = CRPCDataset(
            csv_file=config["data_path"],
            include_text=config["use_text"],
            text_columns=config["text_columns"]
        )
        actual_feature_dim = temp_dataset.features.shape[1]

        # Use standard dataloaders
        train_loader, val_loader = create_dataloaders(
            csv_file=config["data_path"],
            mri_base_dir=config["mri_dir"] if config["use_mri"] else None,
            batch_size=config["batch_size"],
            num_workers=config["num_workers"],
            split_ratio=0.8,
            seed=config["seed"],
            include_mri=config["use_mri"],
            time_points=config["mri_time_points"],
            image_size=config["mri_image_size"],
            num_slices=config["mri_num_slices"],
            include_text=config["use_text"],
            text_columns=config["text_columns"],
            bert_model_path=config["bert_model_path"],
            text_max_length=config["text_max_length"],
            use_smote=config.get("use_smote", True)
        )

    print(f"[INFO] Detected actual numeric feature dimension: {actual_feature_dim}")

    # Initialize model based on configuration
    if use_temporal:
        # Create MRI encoder based on configuration
        mri_encoder = None
        if config.get("use_mri", False) and config.get("use_enhanced_mri", False):
            # Use the enhanced integration module
            mri_encoder = EnhancedTemporalMRIBlock(
                input_channels=1,
                base_filters=config["mri_base_filters"],
                n_time_points=len(config["mri_time_points"]),
                num_slices=config["mri_num_slices"],
                dropout=config["dropout"],
                output_dim=config["mri_output_dim"],
                use_temporal_attention=config["mri_use_attention"],
                use_spatial_attention=True,
                use_slice_attention=True,
                use_time_embedding=config.get("use_time_embedding", True),
                temporal_fusion=config.get("temporal_fusion", "transformer"),
                use_enhanced_3d=True,
                volume_size=(config["mri_num_slices"], config["mri_image_size"][0], config["mri_image_size"][1]),
                use_roi_extraction=config.get("use_roi", False),
                use_quality_weighting=config.get("use_quality", False),
                use_adaptive_patches=config.get("use_patches", False),
                use_multi_scale=config.get("use_multi_scale", True),
                mode=config.get("mri_mode", "hybrid")
            )

            # Note: Radiomics parameters would need to be added to the EnhancedVolumetricMRIBlock
            # and EnhancedTemporalMRIBlock classes to enable these features
            print("[INFO] Using enhanced 3D volumetric MRI with integration module")

        # Temporal model with SOTA improvements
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
            # MRI parameters
            use_mri=config.get("use_mri", False),
            mri_output_dim=config.get("mri_output_dim", 128),
            mri_time_points=len(config.get("mri_time_points", [])),
            mri_num_slices=config.get("mri_num_slices", 24),
            mri_base_filters=config.get("mri_base_filters", 32),
            mri_use_attention=config.get("mri_use_attention", True),
            # Enhanced MRI parameters
            mri_temporal_fusion=config.get("temporal_fusion", "transformer"),
            mri_spatial_attention=config.get("mri_spatial_attention", True),
            # Text parameters
            use_text=config.get("use_text", False),
            text_embedding_dim=config.get("text_embedding_dim", 384),
            freeze_bert=config.get("freeze_bert", True),
            # Cross-modal integration
            use_cross_modal_attention=config.get("use_cross_modal_attention", True),
            # Temporal attention
            use_temporal_attention=config.get("use_temporal_attention", True),
            # Skip connection
            use_skip=config.get("use_skip", True),
            # SOTA improvements
            use_feature_importance=config.get("use_feature_importance", True),
            use_calibration=config.get("use_calibration", True),
            use_hard_case_detection=config.get("use_hard_case_detection", True),
            confidence_alpha=config.get("confidence_alpha", 0.05),
            device=device
        )

        # Replace the MRI encoder if we're using enhanced 3D volumetric MRI
        if mri_encoder is not None:
            model.mri_encoder = mri_encoder
            print("[INFO] Replaced default MRI encoder with enhanced 3D volumetric MRI encoder")
    else:
        # Standard model with SOTA improvements
        model = CRPCModel(
            actual_input_dim=actual_feature_dim,  # From the CSV
            target_input_dim=config["input_dim"],  # Target dimension after adaptation
            hidden_dims=config["hidden_dims"],
            dropout=config["dropout"],
            n_heads=config.get("n_heads", 4),
            use_uncertainty=config.get("use_uncertainty", True),
            use_transformers=config.get("use_transformers", True),
            n_transformer_layers=config.get("n_transformer_layers", 2),
            use_clinical_features=config.get("use_clinical_features", True),
            time_points=config.get("time_points", ["1M", "3M", "6M", "1Y"]),
            use_psa_dynamics=config.get("use_psa_dynamics", True),
            use_time_embedding=config.get("use_time_embedding", True),
            stabilize_training=config.get("stabilize_training", True),
            # MRI parameters
            use_mri=config.get("use_mri", False),
            mri_output_dim=config.get("mri_output_dim", 128),
            mri_time_points=len(config.get("mri_time_points", [])),
            mri_num_slices=config.get("mri_num_slices", 24),
            mri_base_filters=config.get("mri_base_filters", 32),
            mri_use_attention=config.get("mri_use_attention", True),
            # Text parameters
            use_text=config.get("use_text", False),
            text_embedding_dim=config.get("text_embedding_dim", 384),
            freeze_bert=config.get("freeze_bert", True),
            # SOTA-related parameters
            use_temperature_scaling=config.get("use_calibration", False),
            init_temperature=config.get("init_temperature", 1.0),
            use_cross_modal_attention=config.get("use_cross_modal_attention", False)
        )

    # All SOTA improvements are configured via the config dict
    # The trainer will read the necessary parameters from there
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config
    )

    # Train
    trainer.train()


if __name__ == "__main__":
    main()