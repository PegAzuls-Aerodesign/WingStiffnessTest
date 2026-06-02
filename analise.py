import pandas as pd
from math import sqrt

from src.data_processing.load_data import load_data

df = load_data('assets/output/aruco_g.csv')

media_tvec_inicio_x = df['tvec_x'].head(5).mean()
media_tvec_inicio_y = df["tvec_y"].head(5).mean()

media_tvec_final_x = df["tvec_x"].tail(5).mean()
media_tvec_final_y = df["tvec_y"].tail(5).mean()

diferenca_x = pow(media_tvec_final_x - media_tvec_inicio_x, 2)
diferenca_y = pow(media_tvec_final_y - media_tvec_inicio_y, 2)
distancia_euclidiana = sqrt(diferenca_x + diferenca_y)

print(distancia_euclidiana)