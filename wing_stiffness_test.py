from src.calibration.camera_calibration import camera_calibration

camera_calibration(
   images_path='images_calibration\\chessboard\\iphone_xr',
   npz_path='camera_params.npz',
   chessboard_size=(9, 6),
   images_extension='jpeg',
   charuco=False
)