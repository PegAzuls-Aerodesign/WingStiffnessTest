import streamlit as st
import os
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2

# Import project modules
from src.calibration.camera_calibration import camera_calibration
from src.detection.capture_video import capture_video
from src.data_processing.load_data import load_data
from src.detection.aruco.enum_aruco import ArucoEnum
from analise import calculate_markers_displacement, calculate_percentage_difference

# Set Page Config
st.set_page_config(
    page_title="PegAzuls - Teste de Rigidez de Asa",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for theme styling
st.markdown("""
<style>
    .main-title {
        color: #1E3A8A;
        font-family: 'Outfit', 'Inter', sans-serif;
        font-weight: 700;
        margin-bottom: 5px;
    }
    .subtitle {
        color: #4B5563;
        font-family: 'Inter', sans-serif;
        font-size: 1.1rem;
        margin-bottom: 25px;
    }
    .stButton>button {
        background-color: #1E3A8A;
        color: white;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.5rem 1.5rem;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #3B82F6;
        border-color: #3B82F6;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    .metric-card {
        background-color: #F3F4F6;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #1E3A8A;
        margin-bottom: 10px;
    }
    .sidebar-logo {
        text-align: center;
        margin-bottom: 20px;
        font-size: 1.8rem;
        font-weight: bold;
        color: #1E3A8A;
    }
</style>
""", unsafe_allow_html=True)

# Helper functions to scan assets
def get_calibration_folders():
    folders = []
    base_paths = ['assets/input/images_calibration/charuco', 'assets/input/images_calibration/chessboard']
    for base in base_paths:
        if os.path.exists(base):
            for d in os.listdir(base):
                full_path = os.path.join(base, d)
                if os.path.isdir(full_path):
                    folders.append(full_path)
    return sorted(folders)

def get_test_videos():
    videos = []
    video_dir = 'assets/input/videos_test'
    if os.path.exists(video_dir):
        for f in os.listdir(video_dir):
            if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                videos.append(os.path.join(video_dir, f))
    return sorted(videos)

def get_camera_param_files():
    npz_dir = 'assets/output'
    if not os.path.exists(npz_dir):
        return []
    return sorted([os.path.join(npz_dir, f) for f in os.listdir(npz_dir) if f.endswith('.npz')])

def get_csv_files():
    csv_dir = 'assets/output'
    if not os.path.exists(csv_dir):
        return []
    return sorted([os.path.join(csv_dir, f) for f in os.listdir(csv_dir) if f.endswith('.csv')])

# Sidebar Navigation
with st.sidebar:
    st.markdown('<div class="sidebar-logo">✈️ PegAzuls</div>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### Menu de Navegação")
    tab_selection = st.radio(
        "Selecione uma etapa:",
        ["1. Calibração da Câmera", "2. Rastreamento de Marcadores", "3. Análise de Rigidez"]
    )
    st.markdown("---")
    st.markdown("### Sobre o Projeto")
    st.info(
        "Este sistema permite testar a rigidez de asas de aerodesign "
        "utilizando visão computacional para rastrear marcadores ArUco/ChArUco "
        "e calcular o deslocamento/deflexão resultante."
    )

# Page Title
st.markdown('<h1 class="main-title">Ensaio de Rigidez de Asa ✈️</h1>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Interface gráfica interativa para calibração, rastreamento e análise.</div>', unsafe_allow_html=True)

# -----------------
# TAB 1: CALIBRATION
# -----------------
if tab_selection == "1. Calibração da Câmera":
    st.header("📸 Calibração da Câmera")
    st.write(
        "Determine a matriz da câmera e os coeficientes de distorção "
        "usando fotos de tabuleiros de calibração (ChArUco ou Chessboard)."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Parâmetros do Tabuleiro")
        
        # Folder selection
        calib_folders = get_calibration_folders()
        folder_option = st.selectbox(
            "Pasta de Imagens de Calibração:",
            calib_folders + ["Outro..."],
            index=0 if calib_folders else 0
        )
        
        if folder_option == "Outro...":
            images_path = st.text_input("Caminho personalizado da pasta:", "assets/input/images_calibration/charuco/samsung_s25_fe_2")
        else:
            images_path = folder_option

        # Chessboard Size
        st.write("**Dimensões do Tabuleiro (número de quadrados internos):**")
        c_col1, c_col2 = st.columns(2)
        with c_col1:
            chessboard_cols = st.number_input("Largura (Colunas):", min_value=3, max_value=30, value=13)
        with c_col2:
            chessboard_rows = st.number_input("Altura (Linhas):", min_value=3, max_value=30, value=9)

        # Image Extension
        img_ext = st.text_input("Extensão das imagens:", "jpg")

        # Board Type
        is_charuco = st.checkbox("Usar ChArUco (se falso, usa Chessboard padrão)", value=True)

        if is_charuco:
            st.subheader("Dimensões do ChArUco")
            s_col1, s_col2 = st.columns(2)
            with s_col1:
                square_len = st.number_input("Tamanho do Quadrado (metros):", min_value=0.001, max_value=1.0, value=0.020, format="%.4f")
            with s_col2:
                marker_len = st.number_input("Tamanho do Marcador (metros):", min_value=0.001, max_value=1.0, value=0.015, format="%.4f")

            # Dictionary select
            dict_options = {enum_member.name: enum_member.value for enum_member in ArucoEnum}
            selected_dict_name = st.selectbox(
                "Dicionário ArUco:",
                list(dict_options.keys()),
                index=list(dict_options.keys()).index("DICT_6X6_250") if "DICT_6X6_250" in dict_options else 0
            )
            selected_dict_value = dict_options[selected_dict_name]
        else:
            square_len = 0.03
            marker_len = 0.02
            selected_dict_value = 0

    with col2:
        st.subheader("Configurações de Pré-processamento")
        use_prep = st.checkbox("Ativar Pré-processamento", value=False)
        use_clahe = st.checkbox("Usar CLAHE (Melhoria de Contraste)", value=False, disabled=not use_prep)
        use_sharp = st.checkbox("Usar Filtro de Nitidez (Sharpening)", value=False, disabled=not use_prep)
        
        st.markdown("---")
        st.subheader("Arquivo de Saída")
        npz_output = st.text_input("Salvar parâmetros como (.npz):", "assets/output/camera_params.npz")

        st.markdown("### Execução")
        if st.button("Iniciar Calibração"):
            if not os.path.exists(images_path):
                st.error(f"Erro: O caminho especificado '{images_path}' não existe.")
            else:
                with st.spinner("Processando imagens de calibração... Por favor, aguarde."):
                    try:
                        # We call camera_calibration. Note: preprocessing_debug is False
                        # to avoid blocking cv2.imshow popups.
                        camera_data = camera_calibration(
                            images_path=images_path,
                            npz_path=npz_output,
                            chessboard_size=(chessboard_cols, chessboard_rows),
                            images_extension=img_ext,
                            charuco=is_charuco,
                            aruco_dict_type=selected_dict_value,
                            square_length=square_len,
                            marker_length=marker_len,
                            use_preprocessing=use_prep,
                            use_clahe=use_clahe,
                            use_sharpening=use_sharp,
                            preprocessing_debug=False
                        )
                        
                        if camera_data is not None:
                            st.success("🎉 Calibração realizada com sucesso!")
                            rms_val = camera_data.get("rms")
                            rms_display = f"{rms_val:.4f} pixels" if rms_val is not None else "N/A (carregado de arquivo existente)"
                            st.markdown(
                                f'<div class="metric-card">'
                                f'<h4>Resultados da Calibração:</h4>'
                                f'<ul>'
                                f'<li><b>Erro RMS de reprojeção:</b> {rms_display}</li>'
                                f'<li><b>Matriz da Câmera (fx, fy):</b> {camera_data["camera_matrix"][0,0]:.2f}, {camera_data["camera_matrix"][1,1]:.2f}</li>'
                                f'<li><b>Ponto Principal (cx, cy):</b> {camera_data["camera_matrix"][0,2]:.2f}, {camera_data["camera_matrix"][1,2]:.2f}</li>'
                                f'</ul>'
                                f'</div>',
                                unsafe_allow_html=True
                            )
                            st.subheader("Matriz da Câmera Completa:")
                            st.dataframe(camera_data["camera_matrix"])
                            st.subheader("Coeficientes de Distorção:")
                            st.write(camera_data["dist_coeffs"].ravel())
                        else:
                            st.error("Erro: A calibração falhou devido a erro RMS muito alto ou tabuleiro não detectado.")
                    except Exception as e:
                        st.error(f"Erro durante a calibração: {str(e)}")

# -----------------
# TAB 2: MARKER TRACKING
# -----------------
elif tab_selection == "2. Rastreamento de Marcadores":
    st.header("🎯 Rastreamento de Marcadores ArUco em Vídeo")
    st.write(
        "Carregue os parâmetros da câmera calibrada e execute o rastreamento "
        "de marcadores ArUco em um vídeo de ensaio."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("1. Configurações de Câmera")
        camera_files = get_camera_param_files()
        if not camera_files:
            st.warning("⚠️ Nenhum arquivo de parâmetros de câmera (.npz) encontrado em assets/output/. Por favor, calibre a câmera primeiro.")
            selected_npz = st.text_input("Caminho do arquivo .npz:", "assets/output/camera_params.npz")
        else:
            selected_npz = st.selectbox("Selecione os parâmetros da Câmera:", camera_files)

        st.subheader("2. Seleção de Vídeo")
        test_videos = get_test_videos()
        video_option = st.selectbox(
            "Selecione o Vídeo de Ensaio:",
            test_videos + ["Webcam", "Caminho Personalizado..."],
            index=0 if test_videos else 0
        )

        if video_option == "Webcam":
            video_source = 0
        elif video_option == "Caminho Personalizado...":
            video_source = st.text_input("Caminho do arquivo de vídeo:", "assets/input/videos_test/aruco-g.mp4")
        else:
            video_source = video_option

        st.subheader("3. Parâmetros de Medição")
        marker_length = st.number_input("Tamanho do Marcador ArUco (metros):", min_value=0.001, max_value=1.0, value=0.0715, format="%.5f")
        
        dict_options = {enum_member.name: enum_member.value for enum_member in ArucoEnum}
        selected_dict_name = st.selectbox(
            "Dicionário ArUco do Marcador:",
            list(dict_options.keys()),
            index=list(dict_options.keys()).index("DICT_6X6_250") if "DICT_6X6_250" in dict_options else 0
        )
        selected_dict_value = dict_options[selected_dict_name]

    with col2:
        st.subheader("4. Parâmetros de Imagem (Vídeo)")
        use_prep = st.checkbox("Ativar Pré-processamento no Vídeo", value=True)
        use_clahe = st.checkbox("Usar CLAHE", value=True, disabled=not use_prep)
        use_sharp = st.checkbox("Usar Nitidez (Sharpening)", value=True, disabled=not use_prep)

        st.subheader("5. Saída dos Resultados")
        output_csv = st.text_input("Caminho do CSV de saída:", "assets/output/aruco_poses.csv")

    st.markdown("---")
    st.subheader("Vídeo em Tempo Real")
    
    # State tracking for running
    run_btn = st.button("Iniciar Rastreamento")
    
    if run_btn:
        # Load camera data
        if not os.path.exists(selected_npz):
            st.error(f"Erro: Arquivo de parâmetros da câmera '{selected_npz}' não encontrado.")
        elif type(video_source) is str and not os.path.exists(video_source) and video_source != "0":
            st.error(f"Erro: Arquivo de vídeo '{video_source}' não encontrado.")
        else:
            try:
                # Load parameters
                npz_data = np.load(selected_npz)
                camera_matrix = npz_data['camera_matrix']
                dist_coeffs = npz_data['dist_coeffs']
                
                st.info(f"Parâmetros carregados de: {selected_npz}")
                
                # Setup placeholders for UI updates
                video_placeholder = st.empty()
                status_placeholder = st.empty()
                
                # Callback to display video stream
                def stream_frame(img, frame_count):
                    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    video_placeholder.image(rgb_img, channels="RGB", use_container_width=True)
                    status_placeholder.text(f"Processando frame {frame_count}...")
                    return True  # Keep processing

                with st.spinner("Processando vídeo e detectando marcadores..."):
                    poses = capture_video(
                        camera_matrix=camera_matrix,
                        dist_coeffs=dist_coeffs,
                        marker_length=marker_length,
                        video_source=video_source,
                        output_file=output_csv,
                        aruco_dict_type=selected_dict_value,
                        use_preprocessing=use_prep,
                        use_clahe=use_clahe,
                        use_sharpening=use_sharp,
                        preprocessing_debug=False,
                        show_window=False, # Headless window, render inside Streamlit!
                        on_frame=stream_frame
                    )
                
                st.success(f"🎉 Rastreamento concluído! Dados salvos em '{output_csv}'")
                
                # Show preview of CSV
                if os.path.exists(output_csv):
                    df = load_data(output_csv)
                    if df is not None:
                        st.write("### Prévia dos Dados Salvos (Primeiros 10 registros):")
                        st.dataframe(df.head(10))
            except Exception as e:
                st.error(f"Erro durante o processamento do vídeo: {str(e)}")

# -----------------
# TAB 3: ANALYSIS
# -----------------
elif tab_selection == "3. Análise de Rigidez":
    st.header("📊 Análise de Resultados e Deflexão")
    st.write(
        "Carregue o arquivo CSV de poses gerado e compare o deslocamento "
        "calculado com o deslocamento real de referência."
    )

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Configurações da Análise")
        csv_files = get_csv_files()
        if not csv_files:
            st.warning("⚠️ Nenhum arquivo CSV encontrado em assets/output/.")
            selected_csv = st.text_input("Caminho do arquivo CSV:", "assets/output/aruco_poses.csv")
        else:
            selected_csv = st.selectbox("Selecione o arquivo CSV:", csv_files)

        real_displacement = st.number_input(
            "Deslocamento Real de Referência (cm):",
            min_value=0.0,
            max_value=200.0,
            value=1.85,
            format="%.2f"
        )
        
        st.markdown("---")
        run_analysis = st.button("Calcular Deslocamento")

    with col2:
        st.subheader("Resultados da Análise")
        if run_analysis:
            if not os.path.exists(selected_csv):
                st.error(f"Erro: Arquivo CSV '{selected_csv}' não encontrado.")
            else:
                try:
                    displacements = calculate_markers_displacement(selected_csv)
                    
                    if not displacements:
                        st.warning("Nenhum marcador detectado no arquivo CSV.")
                    else:
                        # Build DataFrame for results
                        results_list = []
                        for marker_id, calculated in displacements.items():
                            diff = calculate_percentage_difference(real_displacement, calculated)
                            results_list.append({
                                "ID do Marcador": marker_id,
                                "Deslocamento Calculado (cm)": f"{calculated:.4f} cm",
                                "Deslocamento Real (cm)": f"{real_displacement:.2f} cm",
                                "Erro Percentual (%)": f"{diff:.2f}%"
                            })
                        
                        df_res = pd.DataFrame(results_list)
                        st.table(df_res)
                        
                        # Set up plotting variables
                        dataset = load_data(selected_csv)
                        
                        st.subheader("📈 Gráficos de Variação Temporal")
                        
                        for marker_id in displacements.keys():
                            dataset_marker = dataset[dataset['marker_id'] == marker_id]
                            
                            # Subfigures for X, Y, Z coordinates variation over time
                            fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10))
                            fig.suptitle(f"Variação dos Eixos X, Y e Z ao Longo dos Frames para o Marcador ID {marker_id}", fontsize=14, color='#1E3A8A', weight='bold')
                            
                            ax1.plot(dataset_marker['frame'], dataset_marker['tvec_x'], marker=',', linestyle='-', color='blue')
                            ax1.set_xlabel('Frame', fontsize=10)
                            ax1.set_ylabel('tvec_x (cm)', fontsize=10)
                            ax1.grid(True, linestyle='--', alpha=0.6)
                            
                            ax2.plot(dataset_marker['frame'], dataset_marker['tvec_y'], marker=',', linestyle='-', color='orange')
                            ax2.set_xlabel('Frame', fontsize=10)
                            ax2.set_ylabel('tvec_y (cm)', fontsize=10)
                            ax2.grid(True, linestyle='--', alpha=0.6)
                            
                            ax3.plot(dataset_marker['frame'], dataset_marker['tvec_z'], marker=',', linestyle='-', color='green')
                            ax3.set_xlabel('Frame', fontsize=10)
                            ax3.set_ylabel('tvec_z (cm)', fontsize=10)
                            ax3.grid(True, linestyle='--', alpha=0.6)
                            
                            plt.tight_layout()
                            st.pyplot(fig)
                            plt.close(fig)
                            
                except Exception as e:
                    st.error(f"Erro durante a análise do arquivo CSV: {str(e)}")
        else:
            st.info("Clique no botão 'Calcular Deslocamento' para iniciar a análise e ver os gráficos.")
