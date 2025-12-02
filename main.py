import re
import os
import argparse
from huggingface_hub import login

import pdfplumber
from pdfplumber.page import Page
from PIL.Image import Image as PIL_Image

import concurrent.futures

from typing import cast

from tqdm import tqdm

from datasets import Dataset, Features, Value, Image as DS_Image, DatasetInfo


FILE = "./assets/SINAPI_Fichas_Especificacao_Tecnica_Insumos.pdf"

def parse_sinapi(page: Page):
    """
    Obtem informações de um item do catalogo SINAPI Insumos.
    """
    patterns = {
        "codigo_sinapi": r"Código do SINAPI:\s*(\d+)",
        "descricao": r"Descrição Básica:\s*(.*?)(?=\nUnidade:)",
        "unidade": r"Unidade:\s*(\w+)",
        "normas": r"Normas Técnicas:\s*(.*?)(?=\nImagem:|\nInformações Gerais:)",
        "informacoes_gerais": r"Informações Gerais:\s*(.*?)(?=\nAtualizado em:)",
        "atualizado_em": r"Atualizado em:\s*(\d{2}/\d{2}/\d{4})"
    }
        
    text = page.extract_text()

    if not text:
        return

    extracted_data: dict[str, str | list[str] | PIL_Image | None] = {}
    
    for key, pattern in patterns.items():
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        if match:
            value = match.group(1).replace('\n', ' ').strip()
            extracted_data[key] = re.sub(r'\s+', ' ', value)
        else:
            extracted_data[key] = None
    
    if not (extracted_data.get("codigo_sinapi") and extracted_data.get("descricao")):
        return
    
    if normas := cast(str, extracted_data["normas"]):
        splitted = normas.split(";")
        extracted_data["normas"] = [norma for norma in splitted if norma and norma != "Imagem:"]

    extracted_data["imagem"] = None

    if page.images:
        largest_image_meta = max(page.images, key=lambda img: img['width'] * img['height'])
        
        bbox = (
            largest_image_meta['x0'],
            largest_image_meta['top'],
            largest_image_meta['x1'],
            largest_image_meta['bottom']
        )
        
        cropped_page = page.crop(bbox)

        extracted_data["imagem"] = cropped_page.to_image(resolution=72).original
    
    return extracted_data


def process_batch(page_range):
    """
    Processa um lote de páginas. 
    Cada processo abre o arquivo independentemente para evitar erros de Pickling.
    """
    extracted_data = []
    with pdfplumber.open(FILE) as pdf:
        for page_num in page_range:
            if page_num < len(pdf.pages):
                page = pdf.pages[page_num]
                try:
                    data = parse_sinapi(page)
                    if data:
                        extracted_data.append(data)
                except Exception as e:
                    print(f"Erro na página {page_num}: {e}")
    return extracted_data

def main():
    parser = argparse.ArgumentParser(description="Converte a base de insumos do Sinapi para Hugging Face Datasets")
    parser.add_argument("--token", required=True, help="Seu token de escrita do HF")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="Número de processos paralelos")

    args = parser.parse_args()

    login(token=args.token)

    print(f"Iniciando conversão com {args.workers} workers...")

    with pdfplumber.open(FILE) as pdf:
        total_pages = len(pdf.pages)
    
    chunk_size = 20 
    chunks = [range(i, min(i + chunk_size, total_pages)) for i in range(0, total_pages, chunk_size)]

    def data_generator():
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
                futures = [executor.submit(process_batch, chunk) for chunk in chunks]
                
                for future in tqdm(concurrent.futures.as_completed(futures), total=len(chunks), desc="Processando Lotes", unit="lote"):
                    batch_results = future.result()
                    for item in batch_results:
                        yield item

    features = Features({
        "codigo_sinapi": Value("string"),
        "descricao": Value("string"),
        "unidade": Value("string"),
        "normas": Value("string"),
        "informacoes_gerais": Value("string"),
        "atualizado_em": Value("string"),
        "imagem": DS_Image()
    })

    dataset = Dataset.from_generator(
        data_generator,
        features=features,
        info = DatasetInfo(
            dataset_name = "Insumos",
            description = "Dataset extraído da Ficha de Especificação Técnica de Insumos para Construção Civil levantados pelo IBGE e Caixa.",
            builder_name = "Raphael Eduardo",
            homepage = "https://www.caixa.gov.br/site/Paginas/downloads.aspx",
            version= "2025.9.0",
            license="cc-by-4.0",
            features=features
        )
    )

    if isinstance(dataset, dict):
        dataset = Dataset.from_dict(dataset)

    results = dataset.push_to_hub("SINAPI-Insumos")

    url = getattr(results, 'commit_url', results)
    print(f"Dataset disponivel em {url}")


if __name__ == "__main__":
    main()
