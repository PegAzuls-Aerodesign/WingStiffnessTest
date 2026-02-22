import pandas as pd

def load_data(file_path: str) -> pd.DataFrame:
   """
   Load data from a CSV file.
   
   Args:
      file_path (str): Path to the CSV file.
   Returns:
      pd.DataFrame: Data loaded from the CSV file.
   """
   
   try:
      data = pd.read_csv(file_path)
      return data
   except FileNotFoundError:
      print(f"File not found: {file_path}")
      return None