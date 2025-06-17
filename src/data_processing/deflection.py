from .load_data import load_data
import numpy as np
import pandas as pd

import pandas as pd

def calculate_deflection(data: pd.DataFrame, marker_id: int, axis: str, ref_frame: int = 1) -> pd.DataFrame:
   """
   Calcula o deslocamento absoluto no eixo Y para um marcador específico.
   Args:
      data (pd.DataFrame): Dados dos marcadores
      marker_id (int): ID do marcador alvo
      ref_frame (int): Frame de referência para o cálculo
      
   Returns:
      pd.DataFrame: DataFrame com coluna 'deflection_y'
   """
   
   marker_data = data[data['marker_id'] == marker_id]
   marker_data = marker_data.sort_values('frame')

   ref_axis = marker_data[marker_data['frame'] == ref_frame][f'tvec_{axis}'].values
   if len(ref_axis) == 0:
      raise ValueError(f"Marker ID {marker_id} not found in reference frame {ref_frame}.")

   marker_data[f'deflection_{axis}'] = (marker_data[f'tvec_{axis}'] - ref_axis[0]).abs()

   return marker_data[['frame', f'deflection_{axis}']]