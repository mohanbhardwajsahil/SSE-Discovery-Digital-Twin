import pandas as pd
import os

def load_data():
    print("Step 1: Loading Data...")
    files = ['train.xlsx', 'test.xlsx', 'all.xlsx']
    dfs = []
    for file in files:
        if os.path.exists(file):
            try:
                df_temp = pd.read_excel(file, sheet_name='Sheet1')
                dfs.append(df_temp)
                print(f"Loaded {file} with {len(df_temp)} rows.")
            except Exception as e:
                print(f"Error loading {file}: {e}")
        else:
            print(f"Warning: {file} not found.")
    
    if not dfs:
        print("None of the specified Excel files were found.")
        return None
        
    df = pd.concat(dfs, ignore_index=True)
    print(f"Total rows before cleaning: {len(df)}")
    print("Columns:", df.columns.tolist())
    return df

if __name__ == "__main__":
    df = load_data()
    if df is not None:
        print("Success!")
