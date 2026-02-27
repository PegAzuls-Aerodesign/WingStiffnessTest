from src.calibration.camera_calibration import camera_calibration
from src.detection.capture_video import capture_video
from src.data_processing.smoothing import simple_moving_average, exponential_moving_average, plot_deflexion_per_frame, savitzky_golay
from src.data_processing.load_data import load_data
from src.data_processing.deflection import calculate_deflection
from src.detection.aruco.enum_aruco import ArucoEnum
import numpy as np

camera_data = camera_calibration(
   images_path='assets/input/images_calibration/chessboard/samsung_a55',
   chessboard_size=(8, 6),
   images_extension='jpg',
   charuco=False
)

video_source='assets/input/videos_test/samsung_a55_5x5.mp4'

video_poses = capture_video(
   camera_matrix=camera_data['camera_matrix'],
   dist_coeffs=camera_data['dist_coeffs'],
   marker_length=0.011,
   video_source=video_source,
   aruco_dict_type=ArucoEnum.DICT_5X5_50
)

plot = True

df = load_data('assets/output/aruco_poses.csv')
print(df)

for marker in df['marker_id'].unique():
   print(f'Processing marker {marker}')

   df_marker = df[df['marker_id'] == marker].copy()

   df_marker['tvec_y'] = savitzky_golay(df_marker['tvec_y'], window_length=20, polyorder=4)
   df_marker['tvec_z'] = savitzky_golay(df_marker['tvec_z'], window_length=20, polyorder=4)

   deflection_data = calculate_deflection(df_marker, marker_id=marker, axis='y')
   print(f'Max deflection (Y-axis): {deflection_data['deflection_y'].max()} m')
   deflection_data = calculate_deflection(df_marker, marker_id=marker, axis='z')
   print(f'Max deflection (Z-axis): {deflection_data['deflection_z'].max()} m')

if plot:
   print(deflection_data)

   plot_deflexion_per_frame(
      deflection_data['frame'],
      deflection_data['deflection_y']
)