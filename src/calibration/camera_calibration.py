import cv2.aruco as aruco
import cv2
import numpy as np
import glob

'''
Reference: https://medium.com/perceptron-perspectives/camera-calibration-explained-enhancing-accuracy-in-computer-vision-applications-8ad1494cc5f2
         https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html   

1. Prepare calibration target: chessboard pattern;
2. Capture images of the chessboard pattern from different angles and distances;
3. Detect corners;
4. Calculate parameters: using detected corners and known dimensions of the squares, compute intrinsic and extrinsic parameters;
5. Reprojection error to assess accuracy of the calibration;
6. Save calibration parameters: save intrinsic and extrinsic parameters for later use in camera applications.
'''

def load_camera_params(npz_path: str) -> dict:
      '''
      Load camera parameters from a .npz file.
      
      Args:
         npz_path (str): path to .npz file containing camera parameters.
         
      Returns:
         dict: dictionary containing camera matrix, distortion coefficients, rotation vectors, and translation vectors.
      '''
      
      if not npz_path.endswith('.npz'):
         raise ValueError("The provided path must be a .npz file.")
      if not glob.glob(npz_path):
         raise FileNotFoundError(f"No file found at the specified path: {npz_path}")
      if not npz_path:
         raise ValueError("The provided path is empty.")
      
      with np.load(npz_path) as data:
         camera_matrix = data['camera_matrix']
         dist_coeffs = data['dist_coeffs']
         rvecs = data['rvecs']
         tvecs = data['tvecs']
      
      return {
         'camera_matrix': camera_matrix,
         'dist_coeffs': dist_coeffs,
         'rvecs': rvecs,
         'tvecs': tvecs
      }

def save_camera_params(npz_path: str, camera_matrix: np.ndarray, dist_coeffs: np.ndarray, rvecs: list, tvecs: list) -> None:
   '''
   Save camera parameters to a .npz file.
   Args:
      npz_path (str): path to save the .npz file.
      camera_matrix (np.ndarray): Camera matrix from calibration.
      dist_coeffs (np.ndarray): Distortion coefficients from calibration.
      rvecs (list): Rotation vectors from calibration.
      tvecs (list): Translation vectors from calibration.
   '''

   np.savez(npz_path, camera_matrix=camera_matrix, dist_coeffs=dist_coeffs, rvecs=rvecs, tvecs=tvecs)

def reprojection_error(object_points: list, image_points: list, rvecs: list, tvecs: list, camera_matrix: np.ndarray, dist_coeffs: np.ndarray) -> float:
   '''
   Calculate the reprojection error for camera calibration.
   
   Args:
      object_points (list): List of 3D points in the real world.
      image_points (list): List of 2D points in the image plane.
      rvecs (list): Rotation vectors from calibration.
      tvecs (list): Translation vectors from calibration.
      camera_matrix (np.ndarray): Camera matrix from calibration.
      dist_coeffs (np.ndarray): Distortion coefficients from calibration.
      
   Returns:
      float: The average reprojection error.
   '''
   mean_error = 0
   
   for i in range(len(object_points)):
      imgpoints2, _ = cv2.projectPoints(object_points[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs)
      error = cv2.norm(image_points[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2) # euclidean distance
      mean_error += error
      
   mean_error /= len(object_points)
      
   if mean_error > 1:
      print(f"Reprojection error is too high: {mean_error:.2f} pixels. Please check the calibration process.")
      print("Possible causes:")
      print("1. Poor quality images (blurry, low resolution).")
      print("2. Low number of images or insufficient variation in angles/distances.")
      print("3. Incorrect chessboard size or pattern.")
      return None
   
   return mean_error

# TO-DO: Implement undistortion function

def camera_calibration(images_path: str, npz_path: str = 'assets/output/camera_params.npz', chessboard_size: tuple = (9, 6), images_extension: str = 'jpg', charuco: bool = False) -> dict:
   '''
   Camera calibration using chessboard/Charuco board images.
   
   Args:
      images_path (str): path to the directory containing calibration images.
      npz_path (str): path to save the calibration parameters as a .npz file.
      chessboard_size (tuple, optional): Size of the chessboard pattern.
      images_extension (str, optional): File extension of the images to be used for calibration.
      charuco (bool, optional): If True, use Charuco board for calibration instead of chessboard.
   '''

   npz_path = npz_path.replace('.npz', f'_{images_path.split("/")[-1]}.npz')
   
   if glob.glob(npz_path):
      camera_params = load_camera_params(npz_path)
      if camera_params:
         print("Camera parameters already exist. Skipping calibration.")
         return camera_params
   
   object_points = []
   image_points = []
   
   try:
      images = glob.glob(f"{images_path}/*.{images_extension}")
   except Exception as e:
      raise FileNotFoundError(f"Error loading images from {images_path}: {e}")
   
   if charuco:
      # TO-DO: Implement Charuco board calibration
      raise NotImplementedError("Charuco board calibration is not implemented yet.")
   else:
      criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

      objp = np.zeros((chessboard_size[1]*chessboard_size[0],3), np.float32)
      objp[:,:2] = np.mgrid[0:chessboard_size[0],0:chessboard_size[1]].T.reshape(-1,2)
      
      image_size = None

   for i, fname in enumerate(images):
      img = cv2.imread(fname)
      if img is None: continue
      
      if image_size is None:
         image_size = img.shape[:2][::-1]

      gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
      
      ret, corners = cv2.findChessboardCorners(gray, chessboard_size, 
                         cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE)
      
      if ret:
         object_points.append(objp)
         corners2 = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria)
         image_points.append(corners2)
         print(f"[{i+1}/{len(images)}] Cantos encontrados em: {fname}")
      else:
         print(f"[{i+1}/{len(images)}] Falha na detecção: {fname}")

      del img
      del gray

   cv2.destroyAllWindows()
   
   if not object_points or not image_points:
      raise ValueError("No valid chessboard corners found in the provided images.")
   
   ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
       object_points, image_points, image_size, None, None
   )

   if not ret:
      raise RuntimeError("Camera calibration failed. Please check the input images and parameters.")
   
   print("Camera calibration successful.")
   
   mean_error = reprojection_error(object_points, image_points, rvecs, tvecs, camera_matrix, dist_coeffs)
   
   if mean_error is None:
      return None
   print(f"Mean reprojection error: {mean_error:.2f} pixels")
   
   save_camera_params(npz_path, camera_matrix, dist_coeffs, rvecs, tvecs)
   
   return {
      'camera_matrix': camera_matrix,
      'dist_coeffs': dist_coeffs,
      'rvecs': rvecs,
      'tvecs': tvecs
   }
