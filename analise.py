import pandas as pd
from math import sqrt

from src.data_processing.load_data import load_data

def calculate_marker_displacement(csv_path: str, aruco_id: int) -> float:
   '''
   Calcula a distância euclidiana entre a posição inicial e final de um marcador ArUco.
   
   Args:
      csv_path (str): Caminho do arquivo CSV com os dados do marcador.
      aruco_id (int): ID do marcador ArUco.
   
   Returns:
      float: Distância euclidiana entre os pontos inicial e final.
   '''
   df = load_data(csv_path)
   df = df[df['marker_id'] == aruco_id]
   
   media_tvec_inicio_x = df['tvec_x'].head(5).mean()
   media_tvec_inicio_y = df["tvec_y"].head(5).mean()
   
   media_tvec_final_x = df["tvec_x"].tail(5).mean()
   media_tvec_final_y = df["tvec_y"].tail(5).mean()
   
   diferenca_x = pow(media_tvec_final_x - media_tvec_inicio_x, 2)
   diferenca_y = pow(media_tvec_final_y - media_tvec_inicio_y, 2)
   distancia_euclidiana = sqrt(diferenca_x + diferenca_y)

   print(f"Arquivo: {csv_path}")
   print(f"ID do Marcador: {aruco_id}")
   print(f"Deslocamento (cm): {distancia_euclidiana:.6f}")

   return distancia_euclidiana


def calculate_percentage_difference(real_value: float, calculated_value: float) -> float:
   '''
   Calcula a diferença percentual entre o valor real e o valor calculado.
   
   Args:
      real_value (float): Valor real (referência).
      calculated_value (float): Valor calculado.
   
   Returns:
      float: Diferença percentual em relação ao valor real.
   '''
   if real_value == 0:
      return 0.0
   
   percentage_diff = abs(real_value - calculated_value) / real_value * 100
   
   print(f"Diferença Percentual: {percentage_diff:.2f}%")

   return percentage_diff


if __name__ == "__main__":
   # aruco_p ; id = 3 ; real_value = 12.20
   # aruco_m ; id = 2 ; real_value = 12.15
   # aruco_g ; id = 2 ; real_value = 15.62
   real_value_p = 12.20
   real_value_m = 12.15
   real_value_g = 15.62

   # print(f"\nResultados para os arquivos CSV originais (Fotos 1):")

   # calculate_percentage_difference(real_value_p, calculate_marker_displacement('assets/output/aruco_p_1.csv', 3))
   # calculate_percentage_difference(real_value_m, calculate_marker_displacement('assets/output/aruco_m_1.csv', 2))
   # calculate_percentage_difference(real_value_g, calculate_marker_displacement('assets/output/aruco_g_1.csv', 2))

   # print(f"\nResultados para os arquivos CSV originais (Fotos 2):")

   # calculate_percentage_difference(real_value_p, calculate_marker_displacement('assets/output/aruco_p_2.csv', 3))
   # calculate_percentage_difference(real_value_m, calculate_marker_displacement('assets/output/aruco_m_2.csv', 2))
   # calculate_percentage_difference(real_value_g, calculate_marker_displacement('assets/output/aruco_g_2.csv', 2))

   # print(f"\nResultados para os vídeo em grayscale (Fotos 1):")

   # calculate_percentage_difference(real_value_p, calculate_marker_displacement('assets/output/aruco_p_1_grayscale.csv', 3))
   # calculate_percentage_difference(real_value_m, calculate_marker_displacement('assets/output/aruco_m_1_grayscale.csv', 2))
   # calculate_percentage_difference(real_value_g, calculate_marker_displacement('assets/output/aruco_g_1_grayscale.csv', 2))

   # print(f"\nResultados para os vídeo em grayscale (Fotos 2):")

   # calculate_percentage_difference(real_value_p, calculate_marker_displacement('assets/output/aruco_p_2_grayscale.csv', 3))
   # calculate_percentage_difference(real_value_m, calculate_marker_displacement('assets/output/aruco_m_2_grayscale.csv', 2))
   # calculate_percentage_difference(real_value_g, calculate_marker_displacement('assets/output/aruco_g_2_grayscale.csv', 2))
   
   # print(f"\nResultados para fotos com pré-processamento (Fotos 2):")
   # calculate_percentage_difference(real_value_p, calculate_marker_displacement('assets/output/aruco_p_2_grayscale_preprocessed.csv', 3))
   # calculate_percentage_difference(real_value_m, calculate_marker_displacement('assets/output/aruco_m_2_grayscale_preprocessed.csv', 2))
   # calculate_percentage_difference(real_value_g, calculate_marker_displacement('assets/output/aruco_g_2_grayscale_preprocessed.csv', 2))

   # print(f"\nResultados para os vídeo com pré-processamento (Fotos 1):")
   # calculate_percentage_difference(real_value_p, calculate_marker_displacement('assets/output/aruco_p_1_grayscale_preprocessed_video.csv', 3))
   # calculate_percentage_difference(real_value_m, calculate_marker_displacement('assets/output/aruco_m_1_grayscale_preprocessed_video.csv', 2))
   # calculate_percentage_difference(real_value_g, calculate_marker_displacement('assets/output/aruco_g_1_grayscale_preprocessed_video.csv', 2))

   # print(f"\nResultados para os vídeo com pré-processamento (Fotos 2):")
   # calculate_percentage_difference(real_value_p, calculate_marker_displacement('assets/output/aruco_p_2_grayscale_preprocessed_video.csv', 3))
   # calculate_percentage_difference(real_value_m, calculate_marker_displacement('assets/output/aruco_m_2_grayscale_preprocessed_video.csv', 2))
   # calculate_percentage_difference(real_value_g, calculate_marker_displacement('assets/output/aruco_g_2_grayscale_preprocessed_video.csv', 2))

   print(f"\nResultados para os vídeo com pré-processamento normal (Fotos 2):")
   calculate_percentage_difference(real_value_p, calculate_marker_displacement('assets/output/aruco_p_2_normal.csv', 3))
   calculate_percentage_difference(real_value_m, calculate_marker_displacement('assets/output/aruco_m_2_normal.csv', 2))
   calculate_percentage_difference(real_value_g, calculate_marker_displacement('assets/output/aruco_g_2_normal.csv', 2))

   print(f"\nResultados para os vídeo com pdi (Fotos 2):")
   calculate_percentage_difference(real_value_p, calculate_marker_displacement('assets/output/aruco_p_2_pdi.csv', 3))
   calculate_percentage_difference(real_value_m, calculate_marker_displacement('assets/output/aruco_m_2_pdi.csv', 2))
   calculate_percentage_difference(real_value_g, calculate_marker_displacement('assets/output/aruco_g_2_pdi.csv', 2))