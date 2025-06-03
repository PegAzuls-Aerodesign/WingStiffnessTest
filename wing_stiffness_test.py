from src.calibration.camera_calibration import camera_calibration
from src.detection.capture_video import capture_video

camera_data = camera_calibration(
   images_path='assets\\input\\images_calibration\\chessboard\\iphone_xr',
   chessboard_size=(9, 6),
   images_extension='jpeg',
   charuco=False
)

video_poses = capture_video(
   camera_matrix=camera_data['camera_matrix'],
   dist_coeffs=camera_data['dist_coeffs'],
   marker_length=0.035,
   video_source="assets\\input\\videos_test\\aruco-fitametrica-9cm.mp4",
)
