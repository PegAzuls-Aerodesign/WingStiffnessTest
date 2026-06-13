from src.calibration.camera_calibration import camera_calibration
from src.detection.capture_video import capture_video
from src.data_processing.load_data import load_data
from src.detection.aruco.enum_aruco import ArucoEnum
import numpy as np
import matplotlib.pyplot as plt

camera_data = camera_calibration(
   images_path='assets/input/images_calibration/charuco/samsung_s25_fe_2',
   chessboard_size=(13, 9),
   images_extension='jpg',
   charuco=True,
   aruco_dict_type=ArucoEnum.DICT_6X6_250.value,
   square_length=0.020, 
   marker_length=0.015 
)

video_source='assets/input/videos_test/aruco-g.mp4'

video_poses = capture_video(
   camera_matrix=camera_data['camera_matrix'],
   dist_coeffs=camera_data['dist_coeffs'],
   marker_length=0.0715,
   video_source=video_source,
   aruco_dict_type=ArucoEnum.DICT_6X6_250.value,
   use_preprocessing=True,
   use_clahe=True,
   use_sharpening=True,
   preprocessing_debug=False
)

df = load_data('assets/output/aruco_poses.csv')

print(df)