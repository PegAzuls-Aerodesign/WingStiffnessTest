import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.signal as savgol_filter

def savitzky_golay(data, window_length=5, polyorder=2) -> np.ndarray:
   """
   Apply Savitzky-Golay filter to smooth the data.
   
   Args:
      data (np.ndarray): Input data to be smoothed.
      window_length (int): Length of the filter window (must be odd).
      polyorder (int): Order of the polynomial used to fit the samples.
   Returns:
      np.ndarray: Smoothed data.
   """
   
   return savgol_filter.savgol_filter(data, window_length=window_length, polyorder=polyorder)

def simple_moving_average(data, window_size=5) -> np.ndarray:
   """
   Apply simple moving average to smooth the data.
   
   Args:
      data (np.ndarray): Input data to be smoothed.
      window_size (int): Size of the moving average window.
   Returns:
      np.ndarray: Smoothed data.
   """
   
   return pd.Series(data).rolling(window=window_size, min_periods=1).mean().to_numpy()

def exponential_moving_average(data, alpha=0.1) -> np.ndarray:
   """
   Apply exponential moving average to smooth the data.
   
   Args:
      data (np.ndarray): Input data to be smoothed.
      alpha (float): Smoothing factor (0 < alpha < 1).
   Returns:
      np.ndarray: Smoothed data.
   """
   
   ema = np.zeros_like(data)
   ema[0] = data[0]
   for i in range(1, len(data)):
      ema[i] = alpha * data[i] + (1 - alpha) * ema[i - 1]
   return ema

def limit_outliers(data: pd.DataFrame, threshold=3) -> pd.DataFrame:
   """
   Limit outliers in the data based on a z-score threshold.
   
   Args:
      data (pd.DataFrame): Input data containing 'tvec_x', 'tvec_y', 'tvec_z'.
      threshold (float): Z-score threshold to identify outliers.
   Returns:
      pd.DataFrame: DataFrame with outliers limited.
   """
   IQR = data.quantile(0.75) - data.quantile(0.25)
   lower_bound = data.quantile(0.25) - threshold * IQR
   upper_bound = data.quantile(0.75) + threshold * IQR
   
   return data[(data > lower_bound) & (data < upper_bound)]

def plot_deflexion_per_frame(frames, tvecs_y):
   frames = np.array(frames)
   #tvecs_x = np.array(tvecs_x)
   tvecs_y = np.array(tvecs_y)
   #tvecs_z = np.array(tvecs_z)
   
   plt.figure(figsize=(12, 8))

   #plt.subplot(3, 1, 1)
   #plt.plot(frames, tvecs_x, label='tvec_x (Direita/Esquerda)')
   #plt.xlabel('Frame')
   #plt.ylabel('Posição X')
   #plt.legend()
   #plt.grid(True)

   plt.subplot(3, 1, 2)
   plt.plot(frames, tvecs_y, label='tvec_y (Altura/Deflexão Vertical)')
   plt.xlabel('Frame')
   plt.ylabel('Posição Y')
   plt.legend()
   plt.grid(True)

   #plt.subplot(3, 1, 3)
   #plt.plot(frames, tvecs_z, label='tvec_z (Profundidade)')
   #plt.xlabel('Frame')
   #plt.ylabel('Posição Z')
   #plt.legend()
   #plt.grid(True)

   plt.tight_layout()
   plt.show()

#