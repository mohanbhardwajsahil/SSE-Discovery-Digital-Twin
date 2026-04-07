import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matminer.featurizers.composition import ElementProperty
from pymatgen.core import Composition
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.decomposition import PCA
import pybamm
from skopt import Optimizer
from skopt.space import Real
import os
import traceback
import sys

# --- Step 1: Load and Clean Your Data ---
def load_and_clean_data():
    print("Step 1: Loading and Cleaning Data...")
    sys.stdout.flush()
    files = ['train.xlsx', 'test.xlsx', 'all.xlsx']
    dfs = []
    for file in files:
        if os.path.exists(file):
            df_temp = pd.read_excel(file, sheet_name='Sheet1')
            dfs.append(df_temp)
            print(f"Loaded {file} with {len(df_temp)} rows.")
        else:
            print(f"Warning: {file} not found.")
    sys.stdout.flush()
    
    if not dfs:
        raise FileNotFoundError("None of the specified Excel files were found.")
        
    df = pd.concat(dfs, ignore_index=True)
    print(f"Total rows before filtering: {len(df)}")
    
    # Improvement 1: Filter by Checked == 1
    if 'Checked' in df.columns:
        df = df[df['Checked'] == 1].copy()
        print(f"Rows after filtering (Checked == 1): {len(df)}")
    
    # Improvement 8: Remove duplicate compositions (average conductivity)
    if 'Reduced Composition' in df.columns and 'Ionic conductivity (S cm-1)' in df.columns:
        # First clean the conductivity to ensure numerical averaging works
        df['conductivity_temp'] = df['Ionic conductivity (S cm-1)'].apply(clean_conductivity)
        df = df.dropna(subset=['conductivity_temp']).copy()
        
        # Average conductivity for same composition
        df = df.groupby('Reduced Composition').agg({
            'conductivity_temp': 'mean',
            'Checked': 'first' # Keep other columns if needed
        }).reset_index()
        df.rename(columns={'conductivity_temp': 'Ionic conductivity (S cm-1)'}, inplace=True)
        print(f"Rows after removing duplicate compositions: {len(df)}")
    
    sys.stdout.flush()
    return df

# --- Step 2: Prepare Target Variable ---
def clean_conductivity(val):
    if pd.isna(val):
        return np.nan
    if isinstance(val, str):
        val = val.strip()
        if val.startswith('<'):
            try:
                num = float(val[1:])
                return num / 2.0
            except ValueError:
                return np.nan
        if val == '':
            return np.nan
        try:
            return float(val)
        except ValueError:
            return np.nan
    return float(val)

def prepare_target(df):
    print("Step 2: Preparing Target Variable...")
    sys.stdout.flush()
    # conductivity is already cleaned in load_and_clean_data for averaging, but let's be safe
    df['conductivity'] = df['Ionic conductivity (S cm-1)'].apply(clean_conductivity)
    df = df.dropna(subset=['conductivity']).copy()
    
    # Create a log-transformed column
    df['log_conductivity'] = np.log10(df['conductivity'])
    
    # Plot 3: Histogram of conductivities
    plt.figure(figsize=(8, 6))
    sns.histplot(df['log_conductivity'], kde=True)
    plt.title("Distribution of log10(Ionic Conductivity)")
    plt.xlabel("log10(σ [S/cm])")
    plt.ylabel("Frequency")
    plt.savefig('conductivity_histogram.png')
    print("Saved conductivity histogram to 'conductivity_histogram.png'")
    
    sys.stdout.flush()
    return df

# --- Step 3: Generate Numerical Features ---
def generate_features(df):
    print("Step 3: Generating Numerical Features...")
    sys.stdout.flush()
    def clean_formula(formula):
        if not isinstance(formula, str):
            formula = str(formula)
        return formula.replace('*', '').strip()

    comp_series = df['Reduced Composition'].apply(clean_formula).apply(Composition)
    ep = ElementProperty.from_preset("magpie")
    feature_df = ep.featurize_dataframe(pd.DataFrame({'composition': comp_series}), 'composition')
    
    X = feature_df.select_dtypes(include=[np.number])
    y = df['log_conductivity'].values
    
    print(f"Feature matrix shape: {X.shape}")
    sys.stdout.flush()
    return X, y, ep

# --- Step 4: Robust Training and Evaluation ---
def train_robust_model(X, y):
    print("Step 4: Robust Training and Evaluation...")
    sys.stdout.flush()
    
    # Improvement 2: Repeat train/test splits (5 random seeds)
    seeds = [42, 123, 7, 101, 2024]
    maes, r2s = [], []
    
    best_rf = None
    best_scaler = None
    best_r2 = -np.inf
    best_split_data = None

    for seed in seeds:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        rf = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=seed)
        rf.fit(X_train_scaled, y_train)
        
        y_pred = rf.predict(X_test_scaled)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        maes.append(mae)
        r2s.append(r2)
        
        if r2 > best_r2:
            best_r2 = r2
            best_rf = rf
            best_scaler = scaler
            best_split_data = (X_test_scaled, y_test, y_pred)

    print(f"Model Performance (over {len(seeds)} seeds):")
    print(f"  MAE = {np.mean(maes):.3f} ± {np.std(maes):.3f} log(S/cm)")
    print(f"  R²  = {np.mean(r2s):.3f} ± {np.std(r2s):.3f}")
    
    # Plot 1: Parity Plot (Predicted vs Actual)
    X_test_scaled, y_test, y_pred = best_split_data
    plt.figure(figsize=(8, 8))
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], 'r--')
    plt.xlabel("Experimental log10(σ [S/cm])")
    plt.ylabel("Predicted log10(σ [S/cm])")
    plt.title(f"Parity Plot (Best R² = {best_r2:.3f})")
    plt.text(min(y_test), max(y_test)-1, f"MAE: {mean_absolute_error(y_test, y_pred):.3f}\nR²: {best_r2:.3f}")
    plt.grid(True)
    plt.savefig('parity_plot.png')
    print("Saved parity plot to 'parity_plot.png'")

    # Feature Importance Plot
    importances = best_rf.feature_importances_
    forest_importances = pd.Series(importances, index=X.columns)
    fig, ax = plt.subplots(figsize=(10, 6))
    forest_importances.sort_values(ascending=False)[:15].plot.bar(ax=ax)
    ax.set_title("Top 15 Feature Importances")
    ax.set_ylabel("Mean decrease in impurity")
    fig.tight_layout()
    plt.savefig('feature_importance.png')
    print("Saved feature importance plot to 'feature_importance.png'")
    
    # Extra Plot 1: Correlation Heatmap of top 15 features
    top_features = forest_importances.sort_values(ascending=False)[:15].index
    corr_matrix = X[top_features].corr()
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Correlation Heatmap of Top 15 Features")
    plt.tight_layout()
    plt.savefig('feature_correlation_heatmap.png')
    print("Saved feature correlation heatmap to 'feature_correlation_heatmap.png'")

    # Extra Plot 2: Residual Plot
    residuals = y_test - y_pred
    plt.figure(figsize=(8, 6))
    plt.scatter(y_pred, residuals, alpha=0.5)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel("Predicted log10(σ [S/cm])")
    plt.ylabel("Residuals")
    plt.title("Residual Plot")
    plt.grid(True)
    plt.savefig('residual_plot.png')
    print("Saved residual plot to 'residual_plot.png'")
    
    sys.stdout.flush()
    return best_rf, best_scaler

# --- Extra Plot 3: Chemical Space Visualization ---
def plot_chemical_space(X, best_comp_feats=None):
    print("Generating Chemical Space Visualization (PCA)...")
    sys.stdout.flush()
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    
    plt.figure(figsize=(10, 8))
    plt.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.4, label='Dataset Materials', c='blue')
    
    if best_comp_feats is not None:
        best_pca = pca.transform(best_comp_feats)
        plt.scatter(best_pca[:, 0], best_pca[:, 1], c='red', s=100, marker='*', label='Best BO Candidate', edgecolors='black')
    
    plt.xlabel(f"PCA 1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    plt.ylabel(f"PCA 2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    plt.title("Chemical Space Distribution (PCA)")
    plt.legend()
    plt.grid(True)
    plt.savefig('chemical_space_pca.png')
    print("Saved chemical space PCA plot to 'chemical_space_pca.png'")
    sys.stdout.flush()

# --- Improvement 4: Learning Curve ---
def plot_learning_curve(X, y):
    print("Generating Learning Curve...")
    sys.stdout.flush()
    train_sizes = [0.2, 0.4, 0.6, 0.8, 1.0]
    maes = []
    
    # Split once for a consistent test set
    X_train_full, X_test, y_train_full, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    for size in train_sizes:
        if size < 1.0:
            X_train_sub, _, y_train_sub, _ = train_test_split(X_train_full, y_train_full, train_size=size, random_state=42)
        else:
            X_train_sub, y_train_sub = X_train_full, y_train_full
            
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_sub)
        X_test_scaled = scaler.transform(X_test)
        
        rf = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42)
        rf.fit(X_train_scaled, y_train_sub)
        
        y_pred = rf.predict(X_test_scaled)
        maes.append(mean_absolute_error(y_test, y_pred))
        
    plt.figure(figsize=(8, 6))
    plt.plot([s * 100 for s in train_sizes], maes, 'go-')
    plt.xlabel("Training Set Size (%)")
    plt.ylabel("Test MAE (log10(σ))")
    plt.title("Learning Curve")
    plt.grid(True)
    plt.savefig('learning_curve.png')
    print("Saved learning curve to 'learning_curve.png'")
    sys.stdout.flush()

# --- Improvement 3: Uncertainty Quantification ---
def predict_with_uncertainty(composition, ep, rf, scaler):
    """Predict log10(conductivity) with uncertainty (std of tree predictions)."""
    if isinstance(composition, str):
        composition = Composition(composition.replace('*', '').strip())
    dummy = pd.DataFrame({'composition': [composition]})
    feats = ep.featurize_dataframe(dummy, 'composition')
    X_new = feats.select_dtypes(include=[np.number])
    X_new_scaled = scaler.transform(X_new)
    
    # Get predictions from each tree
    tree_preds = np.array([tree.predict(X_new_scaled)[0] for tree in rf.estimators_])
    mean_pred = np.mean(tree_preds)
    std_pred = np.std(tree_preds)
    
    return mean_pred, std_pred, 10**mean_pred

# --- Step 6: Digital Twin Simulation ---
def run_digital_twin(conductivity_S_per_cm, C_rate=1, comp_name="Candidate"):
    print(f"Step 6: Digital Twin for {comp_name}...")
    sys.stdout.flush()
    try:
        model = pybamm.lithium_ion.DFN()
        param = pybamm.ParameterValues("Chen2020")
        param.update({"Solid electrolyte conductivity [S.m-1]": conductivity_S_per_cm * 100})
        sim = pybamm.Simulation(model, parameter_values=param)
        t_end = 3600 / C_rate
        sol = sim.solve([0, t_end])
        
        plt.figure(figsize=(8, 6))
        plt.plot(sol["Time [h]"].entries, sol["Terminal voltage [V]"].entries)
        plt.xlabel("Time (h)")
        plt.ylabel("Voltage (V)")
        plt.title(f"Discharge at {C_rate}C, σ = {conductivity_S_per_cm:.2e} S/cm")
        plt.grid(True)
        plt.savefig(f'digital_twin_{comp_name}.png')
        print(f"Saved digital twin curve to 'digital_twin_{comp_name}.png'")
        sys.stdout.flush()
        return sol["Discharge capacity [A.h]"].entries[-1]
    except Exception as e:
        print(f"Error in digital twin: {e}")
        sys.stdout.flush()
        return None

# --- Step 7: Bayesian Optimization with Convergence Plot and CSV Save ---
def optimize_composition(ep, rf, scaler):
    print("Step 7: Bayesian Optimization...")
    sys.stdout.flush()
    
    all_candidates = []
    best_objectives = []

    def objective(params):
        x, y = params
        if 7 - 3*x - 3*y <= 0:
            return 10
        comp = f"Li{7-3*x-3*y:.2f}Ga{x:.2f}Ta{y:.2f}La3Zr2O12"
        mean_log, std_log, cond = predict_with_uncertainty(comp, ep, rf, scaler)
        
        all_candidates.append({
            'composition': comp,
            'Ga': x,
            'Ta': y,
            'predicted_log_sigma': mean_log,
            'uncertainty_std': std_log,
            'predicted_sigma': cond
        })
        return -mean_log

    space = [Real(0.0, 0.5, name='Ga'), Real(0.0, 0.5, name='Ta')]
    optimizer = Optimizer(dimensions=space, base_estimator="GP", n_initial_points=10, acq_func="EI")

    for i in range(20):
        next_x = optimizer.ask()
        y_val = objective(next_x)
        optimizer.tell(next_x, y_val)
        best_objectives.append(-min(optimizer.yi))
        print(f"Iter {i+1}: best log10(σ)={best_objectives[-1]:.3f}")
        sys.stdout.flush()

    # Plot 2: Bayesian Optimization Convergence
    plt.figure(figsize=(8, 6))
    plt.plot(range(1, 21), best_objectives, 'bo-')
    plt.xlabel("Iteration")
    plt.ylabel("Best log10(σ [S/cm])")
    plt.title("Bayesian Optimization Convergence")
    plt.grid(True)
    plt.savefig('bo_convergence.png')
    print("Saved BO convergence plot to 'bo_convergence.png'")

    # Improvement 6: Save all BO candidates to CSV
    pd.DataFrame(all_candidates).to_csv('bo_candidates.csv', index=False)
    print("Saved all BO candidates to 'bo_candidates.csv'")

    best_res = optimizer.get_result()
    best_comp = f"Li{7-3*best_res.x[0]-3*best_res.x[1]:.2f}Ga{best_res.x[0]:.2f}Ta{best_res.x[1]:.2f}La3Zr2O12"
    log_best, _, best_cond = predict_with_uncertainty(best_comp, ep, rf, scaler)
    print(f"\nBest Found: {best_comp}, σ = {best_cond:.2e}")
    sys.stdout.flush()
    return best_comp, best_cond

def main():
    print("Main started...")
    sys.stdout.flush()
    
    df = load_and_clean_data()
    df = prepare_target(df)
    X, y, ep = generate_features(df)
    rf, scaler = train_robust_model(X, y)
    plot_learning_curve(X, y)
    
    # Example Prediction with uncertainty
    comp_ex = "Li10GeP2S12"
    mean, std, cond = predict_with_uncertainty(comp_ex, ep, rf, scaler)
    print(f"\nExample Prediction: {comp_ex}")
    print(f"  log10(σ) = {mean:.2f} ± {std:.2f}")
    print(f"  σ = {cond:.2e} S/cm")
    
    run_digital_twin(cond, C_rate=0.5, comp_name=comp_ex)
    
    best_comp, best_cond = optimize_composition(ep, rf, scaler)
    run_digital_twin(best_cond, C_rate=0.5, comp_name="Optimized_LLZO")
    
    # Generate PCA plot highlighting best comp
    best_dummy = pd.DataFrame({'composition': [Composition(best_comp.replace('*', '').strip())]})
    best_feats = ep.featurize_dataframe(best_dummy, 'composition').select_dtypes(include=[np.number])
    plot_chemical_space(X, best_comp_feats=best_feats)
    
    print("\nAll tasks completed successfully.")
    sys.stdout.flush()

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Runtime error: {e}")
        traceback.print_exc()
        sys.stdout.flush()
        with open('error_final_v2.log', 'w') as f:
            f.write(traceback.format_exc())
        sys.exit(1)
