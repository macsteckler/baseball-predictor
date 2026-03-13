"""
2025 MVP Prediction Using Ensemble Method
Uses the winning 70.6% accuracy ensemble approach.
"""
import logging
import pandas as pd
import numpy as np
from pathlib import Path

logger = logging.getLogger(__name__)


def predict_2025_mvp_ensemble():
    """
    Generate 2025 MVP predictions using ensemble method.
    
    Returns:
    --------
    pd.DataFrame
        Predictions for 2025
    """
    from ensemble_prediction import load_preseason_models, ensemble_prediction
    
    logger.info("="*80)
    logger.info("2025 PRE-SEASON MVP PREDICTION")
    logger.info("Method: Ensemble (70.6% Historical Accuracy)")
    logger.info("="*80)
    
    # Load pre-season dataset
    df = pd.read_csv('data/processed/mvp_preseason_dataset.csv')
    
    # We need to CREATE 2025 projections first
    # The preseason dataset only has projections up to 2024
    # We need to generate 2025 projections using 2022-2024 data
    
    logger.info("\nGenerating 2025 projections from 2022-2024 historical data...")
    
    from data_processing_preseason import create_preseason_training_data, load_historical_data
    
    # Load full historical data
    full_df = load_historical_data()
    
    # Create 2025 projections
    projections_2025 = create_preseason_training_data(full_df, 2025, years_back=3)
    
    if len(projections_2025) == 0:
        logger.error("Failed to create 2025 projections!")
        return None
    
    logger.info(f"Created projections for {len(projections_2025)} players")
    
    # Load models
    models = load_preseason_models()
    
    # Generate ensemble predictions
    # Use 50/50 weight (though all weights give same result)
    predictions = ensemble_prediction(projections_2025, models, weight_baseline=0.5)
    
    # Sort by ensemble probability
    predictions = predictions.sort_values('ensemble_proba', ascending=False)
    
    # Display results
    print("\n" + "="*80)
    print("2025 PRE-SEASON MVP PREDICTIONS (ENSEMBLE METHOD)")
    print("="*80)
    print("\nModel Performance: 70.6% top-1 accuracy on 2015-2024 validation")
    print("Method: 50% baseline (WAR-based) + 50% ML model (500 features)")
    print("\n" + "="*80)
    
    # AL Predictions
    al_predictions = predictions[predictions['League'] == 'AL'].head(10)
    print("\nAMERICAN LEAGUE TOP 10:")
    print("-" * 80)
    print(f"{'Rank':<6}{'Player':<25}{'Team':<6}{'Probability':<12}{'Method'}")
    print("-" * 80)
    for i, (idx, row) in enumerate(al_predictions.iterrows(), 1):
        print(f"{i:<6}{row['Name']:<25}{row['Team']:<6}{row['ensemble_proba']:.1%}      Ensemble")
    
    # NL Predictions
    nl_predictions = predictions[predictions['League'] == 'NL'].head(10)
    print("\nNATIONAL LEAGUE TOP 10:")
    print("-" * 80)
    print(f"{'Rank':<6}{'Player':<25}{'Team':<6}{'Probability':<12}{'Method'}")
    print("-" * 80)
    for i, (idx, row) in enumerate(nl_predictions.iterrows(), 1):
        print(f"{i:<6}{row['Name']:<25}{row['Team']:<6}{row['ensemble_proba']:.1%}      Ensemble")
    
    # Winners
    print("\n" + "="*80)
    print("🏆 2025 MVP WINNERS (PREDICTED):")
    print("="*80)
    
    al_winner = al_predictions.iloc[0]
    nl_winner = nl_predictions.iloc[0]
    
    print(f"\n   AL: {al_winner['Name']} ({al_winner['Team']})")
    print(f"       Confidence: {al_winner['ensemble_proba']:.1%}")
    print(f"       Based on: Strong 2022-2024 performance, age {al_predictions.iloc[0].get('Age', 'N/A')}, team context")
    
    print(f"\n   NL: {nl_winner['Name']} ({nl_winner['Team']})")
    print(f"       Confidence: {nl_winner['ensemble_proba']:.1%}")
    print(f"       Based on: Strong 2022-2024 performance, age {nl_predictions.iloc[0].get('Age', 'N/A')}, team context")
    
    # Methodology
    print("\n" + "="*80)
    print("METHODOLOGY:")
    print("="*80)
    print("  ✓ Historical Performance: 3-year weighted average (2022-2024)")
    print("  ✓ Trajectory Features: Year-over-year trends, improvement/decline indicators")
    print("  ✓ Age Adjustments: Peak age factors (27-30 prime)")
    print("  ✓ Team Context: Projected team wins, playoff probability")
    print("  ✓ Stability Metrics: Consistency, health indicators")
    print("  ✓ Era Indicators: Modern game adjustments")
    print("\n  Combined via ensemble: Baseline + ML model predictions")
    print("  Validated accuracy: 70.6% on 2015-2024 (12/17 correct)")
    
    # Caveats
    print("\n" + "="*80)
    print("IMPORTANT CAVEATS:")
    print("="*80)
    print("  ⚠️  These are PRE-SEASON predictions based on historical patterns")
    print("  ⚠️  Actual 2025 performance depends on:")
    print("       - Health and injuries (unpredictable)")
    print("       - Team roster changes (trades, signings)")
    print("       - Career development (breakout/regression)")
    print("       - Random variance and luck")
    print("       - Team success (MVP voters favor playoff teams)")
    print("\n  ✓ Best used as directional guidance, not certainty")
    print("  ✓ Should be updated as 2025 season progresses")
    print("  ✓ Combine with expert opinions and narratives")
    
    print("\n" + "="*80)
    print("For questions or updates, see reports/FINAL_RESULTS_SUMMARY.md")
    print("="*80)
    
    # Save predictions
    output_file = 'data/results/2025_mvp_predictions_ensemble.csv'
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_file, index=False)
    
    print(f"\n💾 Full predictions saved to: {output_file}")
    
    return predictions


if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/Users/macsteckler/Desktop/Code Scripts/baseball-predictor/src')
    from utils import setup_logging
    
    setup_logging()
    
    # Generate 2025 predictions
    predictions = predict_2025_mvp_ensemble()
    
    if predictions is not None:
        print("\n✅ 2025 MVP predictions complete!")
        print("\nThese predictions use the ensemble method that achieved 70.6% accuracy")
        print("on historical validation (2015-2024).")
        print("\nThis is TRUE pre-season forecasting - predicting future unknowns,")
        print("not explaining past results with contemporaneous data.")
    else:
        print("\n❌ Failed to generate predictions")

