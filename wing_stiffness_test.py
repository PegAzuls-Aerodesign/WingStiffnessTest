from src.calibration.camera_calibration import camera_calibration
from src.detection.capture_video import capture_video
from src.data_processing.smoothing import simple_moving_average, exponential_moving_average, plot_deflexion_per_frame, savitzky_golay
from src.data_processing.load_data import load_data
from src.data_processing.deflection import calculate_deflection
from src.detection.aruco.enum_aruco import ArucoEnum
import numpy as np
import matplotlib.pyplot as plt

camera_data = camera_calibration(
   images_path='assets/input/images_calibration/charuco/samsung_a16',
   chessboard_size=(10, 7),
   images_extension='jpg',
   charuco=True, 
   aruco_dict_type=ArucoEnum.DICT_4X4_250.value,
   square_length=0.033,
   marker_length=0.025
)

video_source='assets/input/videos_test/samsung_a16_charuco_4x4.mp4'

video_poses = capture_video(
   camera_matrix=camera_data['camera_matrix'],
   dist_coeffs=camera_data['dist_coeffs'],
   marker_length=0.103,
   video_source=video_source,
   aruco_dict_type=ArucoEnum.DICT_4X4_250.value
)

df = load_data('assets/output/aruco_poses.csv')
print(df)