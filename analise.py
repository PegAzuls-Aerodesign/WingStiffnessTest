import pandas as pd
import matplotlib.pyplot as plt
from math import sqrt

from src.data_processing.load_data import load_data

import pandas as pd
from math import sqrt
from typing import Dict

from src.data_processing.load_data import load_data

def calculate_markers_displacement(csv_path: str) -> Dict[int, float]:
   '''
   Calcula a distância euclidiana entre a média das 5 posições iniciais e finais
   para cada marcador ArUco presente no dataset.
   
   Args:
      csv_path (str): Caminho do arquivo CSV com os dados dos marcadores.
   
   Returns:
      Dict[int, float]: Dicionário onde a chave é o ID do marcador e o valor é o seu deslocamento.
   '''
   df = load_data(csv_path)
   
   # Identifica todos os ArUcos (IDs) presentes no dataset
   aruco_ids = df['marker_id'].unique()
   resultados = {}
   
   print(f"Arquivo: {csv_path}")
   
   for aruco_id in aruco_ids:
      # Filtra o dataframe apenas para o marcador da iteração atual
      df_marker = df[df['marker_id'] == aruco_id]
      
      # Ignora se por algum motivo não houver dados
      if df_marker.empty:
         continue
         
      media_tvec_inicio_x = df_marker['tvec_x'].head(5).mean()
      media_tvec_inicio_y = df_marker["tvec_y"].head(5).mean()
      
      media_tvec_final_x = df_marker["tvec_x"].tail(5).mean()
      media_tvec_final_y = df_marker["tvec_y"].tail(5).mean()
      
      diferenca_x = pow(media_tvec_final_x - media_tvec_inicio_x, 2)
      diferenca_y = pow(media_tvec_final_y - media_tvec_inicio_y, 2)
      distancia_euclidiana = sqrt(diferenca_x + diferenca_y)

      print(f"  -> ID do Marcador: {aruco_id} | Deslocamento (cm): {distancia_euclidiana:.6f}")
      
      resultados[aruco_id] = distancia_euclidiana

   return resultados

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

   #print(f"\nResultados para os vídeo com pré-processamento normal (Fotos 2):")
   #calculate_percentage_difference(real_value_p, calculate_marker_displacement('assets/output/aruco_p_2_normal.csv', 3))
   #calculate_percentage_difference(real_value_m, calculate_marker_displacement('assets/output/aruco_m_2_normal.csv', 2))
   #calculate_percentage_difference(real_value_g, calculate_marker_displacement('assets/output/aruco_g_2_normal.csv', 2))
#
   #print(f"\nResultados para os vídeo com pdi (Fotos 2):")
   #calculate_percentage_difference(real_value_p, calculate_marker_displacement('assets/output/aruco_p_2_pdi.csv', 3))
   #calculate_percentage_difference(real_value_m, calculate_marker_displacement('assets/output/aruco_m_2_pdi.csv', 2))
   #calculate_percentage_difference(real_value_g, calculate_marker_displacement('assets/output/aruco_g_2_pdi.csv', 2))

   real = 1.85
   resultados = calculate_markers_displacement('assets/output/aruco_m_teste_final.csv')
   
   for i in resultados:
      print(f"\nResultados para o marcador ID {i}:")
      calculate_percentage_difference(real, resultados[i])

      dataset = load_data('assets/output/aruco_m_teste_final.csv')
      dataset_marker = dataset[dataset['marker_id'] == i]
      
      # subfiguras da variação dos eixos x e y ao longo do tempo
      fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(15, 10))
      fig.suptitle(f"Variação dos Eixos X e Y ao Longo do Tempo para o Marcador ID {i}")
      ax1.plot(dataset_marker['frame'], dataset_marker['tvec_x'], marker=',', linestyle='-', color='blue')
      ax1.set_xlabel('Frame')
      ax1.set_ylabel('tvec_x (cm)')
      ax1.grid()
      ax2.plot(dataset_marker['frame'], dataset_marker['tvec_y'], marker=',', linestyle='-', color='orange')
      ax2.set_xlabel('Frame')
      ax2.set_ylabel('tvec_y (cm)')
      ax2.grid()
      ax3.plot(dataset_marker['frame'], dataset_marker['tvec_z'], marker=',', linestyle='-', color='green')
      ax3.set_xlabel('Frame')
      ax3.set_ylabel('tvec_z (cm)')
      ax3.grid()
      plt.tight_layout()
      plt.show()

   resultados = calculate_markers_displacement('assets/output/aruco_m_teste_final_sem_nitidez.csv')

   for i in resultados:
      print(f"\nResultados para o marcador ID {i} (sem nitidez):")
      calculate_percentage_difference(real, resultados[i])

   resultados = calculate_markers_displacement('assets/output/aruco_poses.csv')

   for i in resultados:
      print(f"\nResultados para o marcador ID {i} (sem nitidez):")
      calculate_percentage_difference(real, resultados[i])

