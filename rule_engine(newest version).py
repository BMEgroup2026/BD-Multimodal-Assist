import pandas as pd
import numpy as np
import os

class LayeredMonitorRule:
    """
    分层监测规则引擎 v2.0 (严格遵循 Phase 2 数据契约)
    核心变更：
    1. 适配纵向时序数据 (bipolar_longitudinal.csv)
    2. 强制引入对数变换 (ln(x+1)) 处理右偏分布
    3. 优先读取 B 算好的标准化特征列 (HRV_z)，消除口径歧义
    """
    def __init__(self, baseline_window=14, trigger_z=-1.5, consecutive_days=3):
        self.baseline_window = baseline_window
        self.trigger_z = trigger_z
        self.consecutive_days = consecutive_days
        
    def calculate_baseline_robust(self, series):
        """
        计算稳健基线（中位数）与个体内标准差
        注意：传入的 series 必须是已经做过 log 变换的数据！
        """
        if len(series) < self.baseline_window:
            return None
        
        recent = series.tail(self.baseline_window)
        median_val = recent.median()
        std_val = recent.std()
        
        # 防止标准差为0导致除零错误（工程鲁棒性）
        if std_val == 0 or pd.isna(std_val):
            std_val = 1.0 
            
        return {'median': median_val, 'intra_sd': std_val}

    def run_simulation(self, df):
        """
        主运行函数：适配纵向数据，优先读取契约列
        """
        results = []
        
        # 检查是否包含 B 同学算好的契约列
        has_contract_features = 'HRV_z' in df.columns
        
        for pid, group in df.groupby('patient_id'):
            group = group.sort_values('day_index' if 'day_index' in group.columns else 'date').reset_index(drop=True)
            counter = 0
            
            for idx, row in group.iterrows():
                history = group.loc[:idx]
                
                # 【核心逻辑】获取 HRV_z
                if has_contract_features:
                    # 契约模式：直接读取 B 算好的 HRV_z (B 已经做过 log 变换和基线计算)
                    # 注意：B 的基线是全局前14天，这里为了演示滚动，我们仍用 history 模拟，
                    # 但真实联调时，A 应直接读取 df 中的 'HRV_z' 列，不再重复计算。
                    # 为简化，此处演示直接读取当前行的 HRV_z (假设 B 已算好)
                    current_hrv_z = row['HRV_z']
                else:
                    # 自算模式 (仅用于 Mock 测试)：必须严格执行对数变换！
                    log_rmssd = np.log(row['RMSSD'] + 1)
                    history_log_rmssd = history['RMSSD'].apply(lambda x: np.log(x + 1))
                    
                    baseline = self.calculate_baseline_robust(history_log_rmssd)
                    if baseline is None:
                        current_hrv_z = 0.0 # 基线学习期
                    else:
                        current_hrv_z = (log_rmssd - baseline['median']) / baseline['intra_sd']

                # 状态判定
                if not has_contract_features and len(history) < self.baseline_window:
                    status = "BASELINE_LEARNING"
                elif current_hrv_z < self.trigger_z:
                    status = "TRIGGER_POCT"
                elif current_hrv_z < -0.5:
                    status = "MILD_WARNING"
                else:
                    status = "NORMAL"
                
                # 连续触发计数器
                if status == "TRIGGER_POCT":
                    counter += 1
                else:
                    counter = 0
                
                actual_trigger = "YES" if counter >= self.consecutive_days else "NO"
                
                results.append({
                    'patient_id': pid,
                    'day_index': row.get('day_index', idx),
                    'rmssd': round(row['RMSSD'], 2),
                    'il6': round(row.get('IL6', 0), 2),
                    'hrv_z': round(current_hrv_z, 3),
                    'coupling_index': round(row.get('Coupling_Index', 0), 3),
                    'daily_status': status,
                    'poct_triggered': actual_trigger
                })
                
        return pd.DataFrame(results)


# ==========================================
# === 智能兼容测试入口 (工程级写法) ===
# ==========================================
if __name__ == "__main__":
    # 1. 优先寻找 B 同学新生成的纵向数据
    longitudinal_csv = "bipolar_longitudinal.csv"
    synthetic_csv = "bipolar_synthetic_data.csv"
    
    engine = LayeredMonitorRule(baseline_window=14, trigger_z=-1.5, consecutive_days=3)
    
    if os.path.exists(longitudinal_csv):
        print(f"✅ 检测到 B 同学的纵向数据 '{longitudinal_csv}'，进入契约联调模式...\n")
        df = pd.read_csv(longitudinal_csv)
        result_df = engine.run_simulation(df)
        
    elif os.path.exists(synthetic_csv):
        print(f"⚠️ 未找到纵向数据，找到横断面数据 '{synthetic_csv}'。")
        print("⛔ 规则引擎无法在横断面数据上计算14天基线！请 B 同学生成纵向数据。\n")
        # 强制进入 Mock 模式演示
        raise SystemExit("请先生成纵向数据！")
        
    else:
        print(f"⚠️ 未找到任何数据文件，启动 Mock (模拟) 数据演示模式...\n")
        # 生成符合新契约的 Mock 数据 (包含对数变换逻辑)
        dates = range(1, 21)
        # 前14天平稳，后6天恶化
        rmssd_vals = [30 + np.random.normal(0, 2) for _ in range(14)] + [22, 20, 18, 16, 15, 14]
        il6_vals = [2.0 + np.random.normal(0, 0.2) for _ in range(14)] + [2.5, 3.0, 4.0, 5.5, 7.0, 9.0]
        
        mock_df = pd.DataFrame({
            'patient_id': 1001,
            'day_index': dates,
            'RMSSD': rmssd_vals,
            'IL6': il6_vals
        })
        
        result_df = engine.run_simulation(mock_df)

    # 2. 统一打印结果
    display_cols = ['day_index', 'rmssd', 'il6', 'hrv_z', 'coupling_index', 'daily_status', 'poct_triggered']
    print(result_df[display_cols].to_markdown(index=False))
    
    trigger_count = (result_df['poct_triggered'] == 'YES').sum()
    print(f"\n🎉 测试完成！共触发 POCT 次数: {trigger_count}")
