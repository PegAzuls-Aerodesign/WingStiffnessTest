"""
Script de diagnóstico ChArUco.
Testa automaticamente todas as combinações de legacyPattern e tamanho de board
em UMA imagem e mostra qual combinação detecta corners.

Uso:
    python charuco_debug.py
"""

import cv2
import numpy as np
import sys

# ── CONFIGURE AQUI ────────────────────────────────────────────────────────────
IMAGE_PATH   = 'assets/input/images_calibration/charuco/samsung_s25_fe/20260601_212156.jpg'
SQUARE_LEN   = 0.020   # metros
MARKER_LEN   = 0.015   # metros
ARUCO_DICT   = cv2.aruco.DICT_6X6_250
# ─────────────────────────────────────────────────────────────────────────────

img = cv2.imread(IMAGE_PATH)
if img is None:
    print(f"ERRO: não conseguiu abrir {IMAGE_PATH}")
    sys.exit(1)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
print(f"Imagem carregada: {img.shape[1]}x{img.shape[0]} px\n")

dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)

params = cv2.aruco.DetectorParameters()
params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
params.adaptiveThreshWinSizeMin = 3
params.adaptiveThreshWinSizeMax = 23
params.adaptiveThreshWinSizeStep = 10
params.minMarkerPerimeterRate = 0.03
params.maxMarkerPerimeterRate = 4.0

charuco_params = cv2.aruco.CharucoParameters()
charuco_params.tryRefineMarkers = True

# Testa diferentes tamanhos ao redor do valor informado
# (9x13 declarado → testa (8,12), (9,13), (10,14))
BASE = (9, 13)
sizes_to_test = [
    (BASE[0] - 1, BASE[1] - 1),
    BASE,
    (BASE[0] + 1, BASE[1] + 1),
]

print("=" * 60)
print(f"{'SIZE':>10} | {'LEGACY':>6} | {'ArUcos':>6} | {'Corners':>7} | Resultado")
print("=" * 60)

best = None

for size in sizes_to_test:
    for legacy in [True, False]:
        try:
            board = cv2.aruco.CharucoBoard(size, SQUARE_LEN, MARKER_LEN, dictionary)
            board.setLegacyPattern(legacy)
            detector = cv2.aruco.CharucoDetector(board, charuco_params, params)

            ch_corners, ch_ids, mk_corners, mk_ids = detector.detectBoard(gray)

            n_aruco   = len(mk_ids) if mk_ids is not None else 0
            n_corners = len(ch_ids) if ch_ids is not None else 0
            ok = "✓ FUNCIONA" if n_corners >= 6 else ("△ poucos" if n_corners > 0 else "✗")

            print(f"{str(size):>10} | {str(legacy):>6} | {n_aruco:>6} | {n_corners:>7} | {ok}")

            if n_corners >= 6 and best is None:
                best = (size, legacy, ch_corners, ch_ids, mk_corners, mk_ids, board)

        except Exception as e:
            print(f"{str(size):>10} | {str(legacy):>6} | {'ERRO':>6} | {'':>7} | {e}")

print("=" * 60)

if best is None:
    print("\n✗ Nenhuma combinação detectou corners suficientes.")
    print("\nVerifique:")
    print("  • O tabuleiro está totalmente visível e bem iluminado na imagem?")
    print("  • Os valores de square_length e marker_length batem com o físico?")
    print("  • O dicionário DICT_6X6_50 é o mesmo usado no calib.io?")
    print("\nTentando detecção raw de ArUcos para confirmar dicionário...")

    raw_detector = cv2.aruco.ArucoDetector(dictionary, params)
    raw_corners, raw_ids, _ = raw_detector.detectMarkers(gray)
    if raw_ids is not None:
        print(f"  → ArUco raw detectou {len(raw_ids)} marcadores com DICT_6X6_50. Dicionário OK.")
        print(f"  → IDs detectados: {sorted(raw_ids.flatten().tolist())}")
    else:
        print("  → ArUco raw também não detectou nada. Verifique o dicionário ArUco.")
else:
    size, legacy, ch_corners, ch_ids, mk_corners, mk_ids, board = best
    print(f"\n✓ Melhor combinação encontrada:")
    print(f"   chessboard_size = {size}")
    print(f"   setLegacyPattern({legacy})")
    print(f"\nUse no camera_calibration:")
    print(f"   chessboard_size={size},")
    print(f"   # e no código: board.setLegacyPattern({legacy})")

    # Salva imagem de debug com corners desenhados
    img_out = cv2.aruco.drawDetectedMarkers(img.copy(), mk_corners, mk_ids)
    img_out = cv2.aruco.drawDetectedCornersCharuco(img_out, ch_corners, ch_ids, (0, 255, 0))
    out_path = 'assets/output/charuco_debug_result.jpg'
    import os; os.makedirs('assets/output', exist_ok=True)
    cv2.imwrite(out_path, img_out)
    print(f"\nImagem de debug salva em: {out_path}")