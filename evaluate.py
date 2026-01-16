"""
Evaluation Module for Skin Cancer Detection
Calculates: Accuracy, Precision, Recall, F1-Score, AUC-ROC

Authors: [Your Name] & Aiman Batool
Date: January 2025
"""

import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class Evaluator:
    """Evaluation metrics calculator"""
    
    def confusion_matrix(self, y_true, y_pred):
        """Calculate confusion matrix"""
        y_true = y_true.flatten()
        y_pred = y_pred.flatten()
        
        tp = np.sum((y_true == 1) & (y_pred == 1))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        
        return {'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn}
    
    def accuracy(self, y_true, y_pred):
        """Accuracy = (TP + TN) / Total"""
        cm = self.confusion_matrix(y_true, y_pred)
        total = cm['TP'] + cm['TN'] + cm['FP'] + cm['FN']
        return (cm['TP'] + cm['TN']) / total if total > 0 else 0
    
    def precision(self, y_true, y_pred):
        """Precision = TP / (TP + FP)"""
        cm = self.confusion_matrix(y_true, y_pred)
        denom = cm['TP'] + cm['FP']
        return cm['TP'] / denom if denom > 0 else 0
    
    def recall(self, y_true, y_pred):
        """Recall = TP / (TP + FN)"""
        cm = self.confusion_matrix(y_true, y_pred)
        denom = cm['TP'] + cm['FN']
        return cm['TP'] / denom if denom > 0 else 0
    
    def specificity(self, y_true, y_pred):
        """Specificity = TN / (TN + FP)"""
        cm = self.confusion_matrix(y_true, y_pred)
        denom = cm['TN'] + cm['FP']
        return cm['TN'] / denom if denom > 0 else 0
    
    def f1_score(self, y_true, y_pred):
        """F1 = 2 * (Precision * Recall) / (Precision + Recall)"""
        p = self.precision(y_true, y_pred)
        r = self.recall(y_true, y_pred)
        return 2 * (p * r) / (p + r) if (p + r) > 0 else 0
    
    def auc_roc(self, y_true, y_pred_proba):
        """Calculate AUC-ROC"""
        y_true = y_true.flatten()
        y_pred_proba = y_pred_proba.flatten()
        
        thresholds = np.unique(y_pred_proba)
        thresholds = np.sort(thresholds)[::-1]
        
        tprs, fprs = [], []
        
        for thresh in thresholds:
            y_pred = (y_pred_proba >= thresh).astype(int)
            cm = self.confusion_matrix(y_true, y_pred)
            
            tpr = cm['TP'] / (cm['TP'] + cm['FN']) if (cm['TP'] + cm['FN']) > 0 else 0
            fpr = cm['FP'] / (cm['FP'] + cm['TN']) if (cm['FP'] + cm['TN']) > 0 else 0
            
            tprs.append(tpr)
            fprs.append(fpr)
        
        tprs = [0] + tprs + [1]
        fprs = [0] + fprs + [1]
        
        auc = sum((fprs[i] - fprs[i-1]) * (tprs[i] + tprs[i-1]) / 2 
                  for i in range(1, len(fprs)))
        
        return abs(auc)
    
    def evaluate(self, y_true, y_pred, y_pred_proba=None):
        """Complete evaluation"""
        metrics = {
            'accuracy': self.accuracy(y_true, y_pred),
            'precision': self.precision(y_true, y_pred),
            'recall': self.recall(y_true, y_pred),
            'specificity': self.specificity(y_true, y_pred),
            'f1_score': self.f1_score(y_true, y_pred),
            'confusion_matrix': self.confusion_matrix(y_true, y_pred)
        }
        
        if y_pred_proba is not None:
            metrics['auc_roc'] = self.auc_roc(y_true, y_pred_proba)
        
        return metrics
    
    def print_evaluation_report(self, y_true, y_pred, y_pred_proba=None, title="Evaluation"):
        """Print formatted evaluation report"""
        metrics = self.evaluate(y_true, y_pred, y_pred_proba)
        cm = metrics['confusion_matrix']
        
        print("\n" + "="*60)
        print(f"📊 {title}")
        print("="*60)
        
        print("\n🔢 CONFUSION MATRIX:")
        print("-"*40)
        print(f"                    Predicted")
        print(f"                 Non-Cancer  Cancer")
        print(f"Actual Non-Cancer   {cm['TN']:5d}    {cm['FP']:5d}")
        print(f"Actual Cancer       {cm['FN']:5d}    {cm['TP']:5d}")
        
        print("\n📈 METRICS:")
        print("-"*40)
        print(f"Accuracy:     {metrics['accuracy']:.4f}  ({metrics['accuracy']*100:.2f}%)")
        print(f"Precision:    {metrics['precision']:.4f}  ({metrics['precision']*100:.2f}%)")
        print(f"Recall:       {metrics['recall']:.4f}  ({metrics['recall']*100:.2f}%)")
        print(f"Specificity:  {metrics['specificity']:.4f}  ({metrics['specificity']*100:.2f}%)")
        print(f"F1-Score:     {metrics['f1_score']:.4f}  ({metrics['f1_score']*100:.2f}%)")
        
        if 'auc_roc' in metrics:
            print(f"AUC-ROC:      {metrics['auc_roc']:.4f}  ({metrics['auc_roc']*100:.2f}%)")
        
        print("="*60 + "\n")
        
        return metrics
    
    def plot_confusion_matrix(self, y_true, y_pred, save_path=None):
        """Plot confusion matrix"""
        try:
            import matplotlib.pyplot as plt
            
            cm = self.confusion_matrix(y_true, y_pred)
            matrix = np.array([[cm['TN'], cm['FP']], [cm['FN'], cm['TP']]])
            
            fig, ax = plt.subplots(figsize=(8, 6))
            im = ax.imshow(matrix, cmap='Blues')
            plt.colorbar(im)
            
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(['Non-Cancer', 'Cancer'])
            ax.set_yticklabels(['Non-Cancer', 'Cancer'])
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
            
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, matrix[i, j], ha='center', va='center', 
                           fontsize=20, fontweight='bold')
            
            ax.set_title('Confusion Matrix - Skin Cancer Detection')
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=150)
                print(f"[INFO] Saved to: {save_path}")
            
            plt.show()
        except ImportError:
            print("[WARNING] matplotlib not installed")