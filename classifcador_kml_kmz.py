import os
from pathlib import Path
import zipfile
from xml.etree import ElementTree as ET
import shutil

DATASET_DIR = Path("dataset")
OUTPUT_DIR = Path("features_out")
FEATURES = ["Polygon", "LineString", "Point"]

def extract_kml_from_kmz(kmz_path):
    with zipfile.ZipFile(kmz_path, 'r') as z:
        for name in z.namelist():
            if name.endswith('.kml'):
                with z.open(name) as kml_file:
                    return kml_file.read().decode('utf-8')
    return None

def extract_features_from_kml(kml_content):
    features = {ftype: [] for ftype in FEATURES}
    try:
        root = ET.fromstring(kml_content)
        # Busca por Placemarks e extrai o tipo de geometria
        for placemark in root.iterfind('.//{http://www.opengis.net/kml/2.2}Placemark'):
            for ftype in FEATURES:
                geom = placemark.find(f'.//{{http://www.opengis.net/kml/2.2}}{ftype}')
                if geom is not None:
                    # Salva o Placemark inteiro, não só o elemento geométrico
                    features[ftype].append(ET.tostring(placemark, encoding='unicode'))
    except Exception as e:
        print(f"Erro ao processar KML: {e}")
    return features

def process_file(file_path, output_dir):
    if file_path.suffix.lower() == ".kmz":
        # Abre KML ou KMZ com tratamento de encoding
        with zipfile.ZipFile(file_path, 'r') as z:
            kml_files = [f for f in z.namelist() if f.endswith(".kml")]
            if not kml_files:
                raise ValueError(f"Nenhum arquivo KML encontrado em {file_path}")
            kml_file = kml_files[0]
            with z.open(kml_file) as f:
                try:
                    kml_content = f.read().decode('utf-8')
                except UnicodeDecodeError:
                    print(f"[WARN] Erro UTF-8 em {file_path}, tentando latin1...")
                    kml_content = f.read().decode('latin1')
    elif file_path.suffix.lower() == ".kml":
        try:
            kml_content = file_path.read_text(encoding='utf-8')
        except UnicodeDecodeError:
            print(f"[WARN] Erro UTF-8 em {file_path}, tentando latin1...")
            kml_content = file_path.read_text(encoding='latin1')
    else:
        return

    if not kml_content:
        print(f"Arquivo vazio ou inválido: {file_path}")
        return

    features = extract_features_from_kml(kml_content)
    kml_template = """<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<kml xmlns=\"http://www.opengis.net/kml/2.2\">\n<Document>\n{feature}\n</Document>\n</kml>"""
    for ftype in ["Point", "LineString", "Polygon"]:
        elems = features.get(ftype, [])
        if not elems:
            continue
        ftype_dir = output_dir / ftype
        ftype_dir.mkdir(parents=True, exist_ok=True)
        for i, elem in enumerate(elems):
            out_file = ftype_dir / f"{file_path.stem}_{i}.kml"
            with open(out_file, "w", encoding="utf-8") as f:
                f.write(kml_template.format(feature=elem))

def main():
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Busca recursiva por todos os arquivos kml/kmz
    all_files = list(DATASET_DIR.rglob("*.kml")) + list(DATASET_DIR.rglob("*.kmz"))
    for fpath in all_files:
        try:
            process_file(fpath, OUTPUT_DIR)
        except Exception as e:
            print(f"Erro ao processar {fpath}: {e}")
            continue
    print("Extração concluída. Veja a pasta 'features_out'.")

if __name__ == "__main__":
    main()