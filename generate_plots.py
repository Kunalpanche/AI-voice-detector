"""
Generate Training Plots and Confusion Matrix
Visualization for the trained model
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import tensorflow as tf
from tensorflow import keras

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)

print("Loading data and model...")

# Load validation data
X_features = np.load('training/X_features.npy')
y_labels = np.load('training/y_labels.npy')

# Split data (same split as training)
from sklearn.model_selection import train_test_split
X_train, X_val, y_train, y_val = train_test_split(
    X_features, y_labels, 
    test_size=0.2, 
    random_state=42, 
    stratify=y_labels
)

print(f"Validation set: {len(X_val)} samples")
print(f"X_val shape: {X_val.shape}")
print(f"y_val shape: {y_val.shape}")

# Load best model
model = keras.models.load_model('saved_model/voice_ai_detector_best.h5')
print("✅ Model loaded successfully")

# ===============================
# Make Predictions
# ===============================
print("\nGenerating predictions...")
y_pred_prob = model.predict(X_val, verbose=0)
y_pred = (y_pred_prob > 0.5).astype(int).flatten()

# ===============================
# Confusion Matrix
# ===============================
print("\nGenerating confusion matrix...")
cm = confusion_matrix(y_val, y_pred)

# Create confusion matrix plot
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Human', 'AI Generated'],
            yticklabels=['Human', 'AI Generated'],
            cbar_kws={'label': 'Count'},
            ax=ax)
ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
ax.set_title('Confusion Matrix - Voice AI Detector\n(Validation Set)', 
             fontsize=14, fontweight='bold', pad=20)

# Add accuracy text
accuracy = (cm[0,0] + cm[1,1]) / cm.sum()
plt.text(0.5, -0.15, f'Overall Accuracy: {accuracy:.2%}', 
         ha='center', transform=ax.transAxes, 
         fontsize=12, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig('saved_model/confusion_matrix.png', dpi=300, bbox_inches='tight')
print("✅ Confusion matrix saved: saved_model/confusion_matrix.png")

# ===============================
# Classification Report
# ===============================
print("\n" + "="*80)
print("CLASSIFICATION REPORT")
print("="*80)
print(classification_report(y_val, y_pred, 
                          target_names=['Human', 'AI Generated'],
                          digits=4))

# ===============================
# Detailed Metrics
# ===============================
print("\n" + "="*80)
print("DETAILED METRICS")
print("="*80)
print(f"\nConfusion Matrix:")
print(f"              Predicted")
print(f"              Human    AI")
print(f"Actual Human  {cm[0][0]:5d}  {cm[0][1]:5d}")
print(f"       AI     {cm[1][0]:5d}  {cm[1][1]:5d}")

print(f"\nTrue Positives (AI correctly detected): {cm[1][1]}")
print(f"True Negatives (Human correctly detected): {cm[0][0]}")
print(f"False Positives (Human misclassified as AI): {cm[0][1]}")
print(f"False Negatives (AI misclassified as Human): {cm[1][0]}")

print(f"\nAccuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Error Rate: {1-accuracy:.4f} ({(1-accuracy)*100:.2f}%)")

# ===============================
# Prediction Distribution
# ===============================
print("\nGenerating prediction distribution plot...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Prediction probability distribution
axes[0].hist(y_pred_prob[y_val == 0], bins=50, alpha=0.7, label='Human', color='blue', edgecolor='black')
axes[0].hist(y_pred_prob[y_val == 1], bins=50, alpha=0.7, label='AI Generated', color='red', edgecolor='black')
axes[0].axvline(x=0.5, color='green', linestyle='--', linewidth=2, label='Decision Threshold')
axes[0].set_xlabel('Predicted Probability', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Frequency', fontsize=12, fontweight='bold')
axes[0].set_title('Prediction Probability Distribution', fontsize=14, fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot 2: Confidence bar chart
correct_predictions = (y_pred == y_val)
avg_confidence_correct = np.mean(np.abs(y_pred_prob[correct_predictions] - 0.5)) * 2
avg_confidence_wrong = np.mean(np.abs(y_pred_prob[~correct_predictions] - 0.5)) * 2

bars = axes[1].bar(['Correct\nPredictions', 'Incorrect\nPredictions'], 
                   [avg_confidence_correct, avg_confidence_wrong],
                   color=['green', 'red'], alpha=0.7, edgecolor='black', linewidth=2)
axes[1].set_ylabel('Average Confidence', fontsize=12, fontweight='bold')
axes[1].set_title('Model Confidence Comparison', fontsize=14, fontweight='bold')
axes[1].set_ylim(0, 1)
axes[1].grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom', fontweight='bold', fontsize=12)

plt.tight_layout()
plt.savefig('saved_model/prediction_distribution.png', dpi=300, bbox_inches='tight')
print("✅ Prediction distribution saved: saved_model/prediction_distribution.png")

# ===============================
# Model Architecture Summary
# ===============================
print("\n" + "="*80)
print("MODEL ARCHITECTURE SUMMARY")
print("="*80)
model.summary()

print("\n" + "="*80)
print("VISUALIZATION COMPLETE")
print("="*80)
print("\nGenerated files:")
print("  • saved_model/confusion_matrix.png")
print("  • saved_model/prediction_distribution.png")
print("\nAll visualizations saved successfully! 🎉")
