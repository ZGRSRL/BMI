import pandas as pd

def read_energy_excel(path_or_file) -> pd.DataFrame:
    """
    Reads all sheets from the Excel file, adds a 'sheet' column,
    and returns a concatenated DataFrame.
    """
    try:
        xls = pd.ExcelFile(path_or_file)
    except Exception as e:
        # Return empty dataframe or raise basic error handled by UI
        print(f"Error reading file: {e}")
        return pd.DataFrame()

    all_dfs = []
    for sheet_name in xls.sheet_names:
        try:
            df = pd.read_excel(xls, sheet_name=sheet_name)
            df['sheet'] = sheet_name
            all_dfs.append(df)
        except Exception as e:
            print(f"Error reading sheet {sheet_name}: {e}")
            continue
    
    if not all_dfs:
        return pd.DataFrame()
        
    final_df = pd.concat(all_dfs, ignore_index=True)
    return final_df
