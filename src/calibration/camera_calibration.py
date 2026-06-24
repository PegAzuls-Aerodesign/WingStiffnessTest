import cv2.aruco as aruco
import cv2
import numpy as np
import glob

from src.detection.aruco.enum_aruco import ArucoEnum
from src.data_processing.preprocessor import process_calibration_image

def load_camera_params(npz_path: str) -> dict:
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
   np.savez(npz_path, camera_matrix=camera_matrix, dist_coeffs=dist_coeffs, rvecs=rvecs, tvecs=tvecs)

def reprojection_error(object_points, image_points, rvecs, tvecs, camera_matrix, dist_coeffs):
   mean_error = 0
   for i in range(len(object_points)):
      imgpoints2, _ = cv2.projectPoints(object_points[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs)
      error = cv2.norm(image_points[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
      mean_error += error
   mean_error /= len(object_points)
   if mean_error > 1:
      print(f"Reprojection error is too high: {mean_error:.2f} pixels.")
      return None
   return mean_error

def camera_calibration(
    images_path: str,
    npz_path: str = 'assets/output/camera_params.npz',
    chessboard_size: tuple = (9, 6),
    images_extension: str = 'jpg',
    charuco: bool = False,
    aruco_dict_type: int = ArucoEnum.DICT_6X6_50.value,
    square_length: float = 0.03,
    marker_length: float = 0.02,
    use_preprocessing: bool = False,
    use_clahe: bool = False,
    use_sharpening: bool = False,
    preprocessing_debug: bool = False
) -> dict:
    
    # NOTE: Preprocessing is disabled by default for calibration.
    # While preprocessing (CLAHE, sharpening) improves marker DETECTION,
    # it can reduce corner PRECISION for calibration, increasing reprojection error.
    # For calibration, accurate corner localization is critical. Enable only if needed.

    npz_path = npz_path.replace('.npz', f'_{images_path.split("/")[-1]}.npz')

    if use_preprocessing:
        npz_path = npz_path.replace('.npz', '_preprocessed.npz')

    if glob.glob(npz_path):
        camera_params = load_camera_params(npz_path)
        if camera_params:
            print(f"Camera parameters already exist. Camera params path {npz_path}. Skipping calibration.")
            return camera_params

    all_object_points = []
    all_image_points = []

    try:
        images = glob.glob(f"{images_path}/*.{images_extension}")
        images.sort()
    except Exception as e:
        raise FileNotFoundError(f"Error accessing images in {images_path}: {str(e)}")

    if not images:
        raise ValueError(f"No images found in {images_path} with extension '{images_extension}'.")

    if charuco:
        dictionary = cv2.aruco.getPredefinedDictionary(ArucoEnum(aruco_dict_type).value)

        charuco_squares = chessboard_size
        board = cv2.aruco.CharucoBoard(charuco_squares, square_length, marker_length, dictionary)

        board.setLegacyPattern(True)

        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.adaptiveThreshWinSizeMin = 3
        params.adaptiveThreshWinSizeMax = 23
        params.adaptiveThreshWinSizeStep = 10
        params.minMarkerPerimeterRate = 0.03
        params.maxMarkerPerimeterRate = 4.0

        charuco_params = cv2.aruco.CharucoParameters()
        charuco_params.tryRefineMarkers = True

        charuco_detector = cv2.aruco.CharucoDetector(board, charuco_params, params)

    else:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        objp = np.zeros((chessboard_size[1] * chessboard_size[0], 3), np.float32)
        objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)

    image_size = None

    for i, fname in enumerate(images):
        img = cv2.imread(fname)
        if img is None:
            print(f"[{i+1}/{len(images)}] Não foi possível ler: {fname}")
            continue

        if image_size is None:
            image_size = img.shape[:2][::-1]

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Pré-processamento de imagem para calibração
        if use_preprocessing:
            gray = process_calibration_image(
                gray,
                use_grayscale=True,
                use_clahe=use_clahe,
                use_sharpening=use_sharpening,
                debug=preprocessing_debug
            )

        if charuco:
            charuco_corners, charuco_ids, marker_corners, marker_ids = charuco_detector.detectBoard(gray)

            # Debug visual: mostra o que foi detectado em cada imagem
            if preprocessing_debug and marker_ids is not None and len(marker_ids) > 0:
                img_debug = cv2.aruco.drawDetectedMarkers(img.copy(), marker_corners, marker_ids)
                if charuco_corners is not None and len(charuco_corners) > 0:
                    img_debug = cv2.aruco.drawDetectedCornersCharuco(img_debug, charuco_corners, charuco_ids, (0, 255, 0))
                scale = min(1.0, 1000 / img_debug.shape[1])
                if scale < 1:
                    img_debug = cv2.resize(img_debug, (0, 0), fx=scale, fy=scale)
                cv2.imshow("Debug Detect", img_debug)
                cv2.waitKey(0)

            MIN_CORNERS = 6
            corners_ok = charuco_corners is not None and len(charuco_corners) >= MIN_CORNERS
            ids_ok = charuco_ids is not None and len(charuco_ids) >= MIN_CORNERS

            if corners_ok and ids_ok:
                obj_points, img_points = board.matchImagePoints(charuco_corners, charuco_ids)

                if obj_points is not None and len(obj_points) >= MIN_CORNERS:
                    all_object_points.append(obj_points)
                    all_image_points.append(img_points)
                    print(f"[{i+1}/{len(images)}] ✓ Charuco detectado: {fname} (corners={len(charuco_ids)})")
                else:
                    print(f"[{i+1}/{len(images)}] ✗ matchImagePoints vazio: {fname}")
                    print(f"    → Verifique se board={charuco_squares}, square={square_length}m, marker={marker_length}m batem com o tabuleiro físico.")
            else:
                n_corners = len(charuco_ids) if charuco_ids is not None else 0
                n_markers = len(marker_ids) if marker_ids is not None else 0
                print(f"[{i+1}/{len(images)}] ✗ Corners não detectados: {fname} (ArUcos={n_markers}, corners={n_corners})")
                if n_markers > 0 and n_corners == 0:
                    print(f"    → ArUcos encontrados mas corners não interpolados.")
                    print(f"      Se o problema persistir, verifique se board.setLegacyPattern(True) é o padrão correto para o seu tabuleiro.")
        else:
            ret, corners = cv2.findChessboardCorners(gray, chessboard_size,
                         cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE)
            if ret:
                all_object_points.append(objp)
                corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                all_image_points.append(corners2)
                print(f"[{i+1}/{len(images)}] ✓ Chessboard detectado: {fname}")
            else:
                print(f"[{i+1}/{len(images)}] ✗ Chessboard não detectado: {fname}")

    cv2.destroyAllWindows()

    if not all_object_points:
        raise ValueError(
            "Nenhuma imagem de calibração válida encontrada.\n"
            "Possíveis causas para ChArUco:\n"
            "  1. board.setLegacyPattern(True/False) errado para o gerador usado.\n"
            "     calib.io → setLegacyPattern(True)  [já configurado]\n"
            "  2. chessboard_size não bate com o tabuleiro físico.\n"
            f"     Configurado: {chessboard_size} quadrados.\n"
            "  3. square_length ou marker_length incorretos.\n"
            f"     Configurado: square={square_length}m, marker={marker_length}m.\n"
            "  4. Imagens com qualidade ruim, desfocadas ou muito distantes."
        )

    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        all_object_points, all_image_points, image_size, None, None
    )

    if not ret:
        raise RuntimeError("Calibração falhou. Verifique as imagens e parâmetros.")

    print("\nCalibração concluída com sucesso.")
    print(f"Camera Matrix:\n{camera_matrix}")
    print(f"Distortion Coefficients:\n{dist_coeffs.ravel()}")
    print(f"RMS re-projection error: {ret:.4f} pixels")

    save_camera_params(npz_path, camera_matrix, dist_coeffs, rvecs, tvecs)

    return {
        'camera_matrix': camera_matrix,
        'dist_coeffs': dist_coeffs,
        'rvecs': rvecs,
        'tvecs': tvecs,
        'rms': ret
    }