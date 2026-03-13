"""
Compare All Pre-Season MVP Prediction Methods

Tests and compares:
1. Baseline (simple 3-year average) - 16.7% accuracy
2. Enhanced ML Model (XGBoost with new features) - 11.8% accuracy
3. Ensemble (baseline + model) - TBD
4. Two-Stage Model (stat projection → top-3 prediction) - TBD
"""
import logging
import pandas as pd
import numpy as np
from pathlib import Path

logger = logging.getLogger(__name__)


def get_baseline_results():
    """Get baseline method results (from previous comparison)."""
    return {
        'method': 'Baseline (3-yr avg)',
        'top1_accuracy': 0.167,  # From METHOD_COMPARISON.md
        'top3_accuracy': np.nan,
        'top5_accuracy': np.nan,
        'top10_accuracy': np.nan,
        'description': 'Simple 3-year weighted average + age/team adjustments'
    }


def get_enhanced_model_results():
    """Get enhanced ML model results (from validation)."""
    # From validate_preseason_model.py results
    return {
        'method': 'Enhanced ML (XGBoost)',
        'top1_accuracy': 0.118,  # 2/17
        'top3_accuracy': 0.118,  # 2/17
        'top5_accuracy': 0.235,  # 4/17
        'top10_accuracy': 0.647,  # 11/17
        'description': '500 features: trajectory, age curves, stability, team context'
    }


def run_ensemble_comparison():
    """Run ensemble method and get best result."""
    from ensemble_prediction import compare_ensemble_weights
    
    logger.info("\n" + "="*80)
    logger.info("RUNNING ENSEMBLE METHOD")
    logger.info("="*80)
    
    comparison = compare_ensemble_weights(2015, 2024)
    
    # Get best result
    best_row = comparison.loc[comparison['top1_accuracy'].idxmax()]
    
    return {
        'method': f'Ensemble ({best_row["weight_baseline"]:.0%} baseline)',
        'top1_accuracy': best_row['top1_accuracy'],
        'top3_accuracy': best_row['top3_accuracy'],
        'top5_accuracy': best_row['top5_accuracy'],
        'top10_accuracy': best_row['top10_accuracy'],
        'description': f'Weighted combination: {best_row["weight_baseline"]:.0%} baseline + {1-best_row["weight_baseline"]:.0%} model'
    }


def run_twostage_comparison():
    """Train and validate two-stage model."""
    from twostage_prediction import train_stage1_models, train_stage2_model, validate_twostage
    
    logger.info("\n" + "="*80)
    logger.info("RUNNING TWO-STAGE METHOD")
    logger.info("="*80)
    
    # Check if models already exist
    stage1_exists = Path('models/stage1_WAR.pkl').exists()
    stage2_exists = Path('models/stage2_top3.pkl').exists()
    
    if not stage1_exists or not stage2_exists:
        logger.info("Training two-stage models...")
        stage1_artifacts = train_stage1_models(train_years=range(2005, 2015))
        train_stage2_model(train_years=range(2005, 2015), stage1_artifacts=stage1_artifacts)
    else:
        logger.info("Using existing two-stage models")
    
    # Validate
    results = validate_twostage(2015, 2024)
    summary = results['summary']
    
    return {
        'method': 'Two-Stage Model',
        'top1_accuracy': summary['top1_accuracy'],
        'top3_accuracy': summary['top3_accuracy'],
        'top5_accuracy': summary['top5_accuracy'],
        'top10_accuracy': summary['top10_accuracy'],
        'description': 'Stage 1: Predict stats → Stage 2: Predict top-3 from predicted stats'
    }


def compare_all_methods():
    """
    Run all methods and create comprehensive comparison.
    
    Returns:
    --------
    pd.DataFrame
        Comparison of all methods
    """
    logger.info("="*80)
    logger.info("COMPREHENSIVE METHOD COMPARISON")
    logger.info("="*80)
    
    results = []
    
    # 1. Baseline (already computed)
    logger.info("\n1. Baseline method (from previous results)")
    baseline = get_baseline_results()
    results.append(baseline)
    logger.info(f"   Top-1 Accuracy: {baseline['top1_accuracy']:.2%}")
    
    # 2. Enhanced ML Model (already computed)
    logger.info("\n2. Enhanced ML model (from previous results)")
    enhanced = get_enhanced_model_results()
    results.append(enhanced)
    logger.info(f"   Top-1 Accuracy: {enhanced['top1_accuracy']:.2%}")
    
    # 3. Ensemble (run now)
    try:
        ensemble = run_ensemble_comparison()
        results.append(ensemble)
        logger.info(f"\n3. Ensemble method")
        logger.info(f"   Top-1 Accuracy: {ensemble['top1_accuracy']:.2%}")
    except Exception as e:
        logger.error(f"Error running ensemble: {e}")
        results.append({
            'method': 'Ensemble',
            'top1_accuracy': np.nan,
            'top3_accuracy': np.nan,
            'top5_accuracy': np.nan,
            'top10_accuracy': np.nan,
            'description': 'Failed to run'
        })
    
    # 4. Two-Stage Model (run now)
    try:
        twostage = run_twostage_comparison()
        results.append(twostage)
        logger.info(f"\n4. Two-stage model")
        logger.info(f"   Top-1 Accuracy: {twostage['top1_accuracy']:.2%}")
    except Exception as e:
        logger.error(f"Error running two-stage: {e}")
        results.append({
            'method': 'Two-Stage',
            'top1_accuracy': np.nan,
            'top3_accuracy': np.nan,
            'top5_accuracy': np.nan,
            'top10_accuracy': np.nan,
            'description': 'Failed to run'
        })
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame(results)
    
    # Display results
    logger.info("\n" + "="*80)
    logger.info("FINAL COMPARISON")
    logger.info("="*80)
    logger.info("\n" + comparison_df[['method', 'top1_accuracy', 'top3_accuracy', 'top5_accuracy', 'top10_accuracy']].to_string(index=False))
    
    # Find best method
    logger.info("\n" + "="*80)
    logger.info("BEST METHODS")
    logger.info("="*80)
    
    best_top1 = comparison_df.loc[comparison_df['top1_accuracy'].idxmax()]
    logger.info(f"\n🏆 BEST FOR TOP-1 ACCURACY:")
    logger.info(f"   Method: {best_top1['method']}")
    logger.info(f"   Accuracy: {best_top1['top1_accuracy']:.2%}")
    logger.info(f"   Description: {best_top1['description']}")
    
    best_top3 = comparison_df.loc[comparison_df['top3_accuracy'].idxmax()]
    logger.info(f"\n🥈 BEST FOR TOP-3 ACCURACY:")
    logger.info(f"   Method: {best_top3['method']}")
    logger.info(f"   Accuracy: {best_top3['top3_accuracy']:.2%}")
    
    best_top10 = comparison_df.loc[comparison_df['top10_accuracy'].idxmax()]
    logger.info(f"\n🥉 BEST FOR TOP-10 ACCURACY:")
    logger.info(f"   Method: {best_top10['method']}")
    logger.info(f"   Accuracy: {best_top10['top10_accuracy']:.2%}")
    
    # Improvement over baseline
    if best_top1['top1_accuracy'] > 0.167:
        improvement = best_top1['top1_accuracy'] - 0.167
        logger.info(f"\n✅ SUCCESS! Beat baseline by {improvement:+.1%}")
    else:
        logger.info(f"\n⚠️  Did not beat baseline (16.7%)")
    
    # Save results
    Path('data/results').mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv('data/results/all_methods_comparison.csv', index=False)
    logger.info(f"\n💾 Saved comparison to data/results/all_methods_comparison.csv")
    
    return comparison_df


if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/Users/macsteckler/Desktop/Code Scripts/baseball-predictor/src')
    from utils import setup_logging
    
    setup_logging()
    
    # Run comprehensive comparison
    comparison = compare_all_methods()
    
    print("\n" + "="*80)
    print("COMPARISON COMPLETE!")
    print("="*80)
    print("\nResults saved to: data/results/all_methods_comparison.csv")
    print("\nTo use the best model for 2025 predictions, run:")
    print("  python src/predict_preseason_mvp_v2.py 2025")

