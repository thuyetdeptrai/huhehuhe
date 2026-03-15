import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import os

class AnomalyDetector:
    def __init__(self, contamination=0.05, random_state=42):
        self.contamination = contamination
        self.random_state = random_state
        self.model = IsolationForest(contamination=self.contamination, random_state=self.random_state)
        self.scaler = StandardScaler()
        self.features = ['Air temperature', 'Process temperature', 'Rotational speed', 'Torque', 'Tool wear']
        
    def fit_predict(self, df):
        print(f"[*] Chạy Isolation Forest với contamination={self.contamination}...")
        X = df[self.features].copy()
        X_scaled = self.scaler.fit_transform(X)
        
        # 1 = bình thường, -1 = bất thường
        preds = self.model.fit_predict(X_scaled)
        
        df_anomaly = df.copy()
        df_anomaly['Anomaly'] = preds
        df_anomaly['Anomaly_Score'] = self.model.decision_function(X_scaled)
        
        n_anomalies = (preds == -1).sum()
        print(f"  -> Tìm thấy {n_anomalies} điểm bất thường trên tổng {len(X)} điểm.")
        return df_anomaly
        
    def analyze_anomalies(self, df_anomaly):
        anomalies = df_anomaly[df_anomaly['Anomaly'] == -1]
        normal = df_anomaly[df_anomaly['Anomaly'] == 1]
        
        print("\n=== Phân tích Điểm Bất Thường ===")
        if 'Machine failure' in anomalies.columns:
            fail_in_anomaly = anomalies['Machine failure'].mean() * 100
            fail_in_normal = normal['Machine failure'].mean() * 100
            print(f"Tỷ lệ hỏng hóc trong cụm bất thường: {fail_in_anomaly:.2f}%")
            print(f"Tỷ lệ hỏng hóc trong cụm bình thường: {fail_in_normal:.2f}%")
        
        # Vẽ biểu đồ phân tán 2D (Torque vs Rotational speed)
        plt.figure(figsize=(8, 6))
        plt.scatter(normal['Rotational speed'], normal['Torque'], alpha=0.5, label='Normal', s=10)
        plt.scatter(anomalies['Rotational speed'], anomalies['Torque'], color='red', label='Anomaly', s=20, marker='x')
        plt.xlabel('Rotational speed')
        plt.ylabel('Torque')
        plt.title('Phát hiện bất thường (Anomaly Detection)')
        plt.legend()
        
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
        fig_dir = os.path.join(project_root, 'outputs', 'figures')
        os.makedirs(fig_dir, exist_ok=True)
        fig_path = os.path.join(fig_dir, 'anomaly_detection.png')
        plt.savefig(fig_path, dpi=300)
        plt.show(block=False)
        plt.close()
        
        return anomalies
