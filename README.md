# Detecção de EPIs com YOLOv8

Projeto de visão computacional para detectar Equipamentos de Proteção Individual (EPIs) em imagens, utilizando fine-tuning do YOLOv8 com um dataset customizado criado no Roboflow.

## 🎯 Objetivo

Treinar e aplicar um modelo de detecção de objetos capaz de identificar a presença (ou ausência) de EPIs em imagens, como parte de um estudo prático de visão computacional e machine learning.

## 🚀 Funcionalidades

- Fine-tuning de um modelo YOLOv8n com dataset próprio (Roboflow)
- Treinamento otimizado para execução em CPU
- Inferência em imagens, com filtro por nível de confiança
- Visualização das detecções com nome da classe, ID e confiança

## 🛠️ Tecnologias utilizadas

- Python
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- OpenCV
- Roboflow

## 📁 Estrutura do projeto

```
TreinamentoDeModelo/
├── treinamento.py                      # Script de treinamento do modelo
├── TesteDoTreinamento.py               # Predição em lote nas imagens de teste
├── VisualizacaoImagensProcessadas.py   # Visualização das detecções com nome/ID/confiança
├── data.yaml                           # Configuração do dataset (gerado pelo Roboflow)
└── README.md
```

## ⚙️ Como usar

### 1. Instale as dependências

```bash
pip install ultralytics roboflow opencv-python
```

### 2. Baixe o dataset (para treinar)

O dataset é baixado automaticamente via Roboflow ao executar o script de treinamento. Você precisa de uma API key gratuita do Roboflow (crie uma conta em [roboflow.com](https://roboflow.com)) e configurá-la no script `treinamento.py`:

```python
rf = Roboflow(api_key="SUA_API_KEY_AQUI")
```

### 3. Treine o modelo

```bash
python treinamento.py
```

O treinamento foi configurado para rodar em CPU (sem GPU), usando fine-tuning a partir dos pesos pré-treinados do YOLOv8n, com camadas iniciais congeladas para acelerar o processo.

### 4. Rode a inferência nas imagens de teste

```bash
python VisualizacaoImagensProcessadas.py
```

Esse script roda o modelo treinado nas imagens de teste, imprime no console o nome e o ID de cada objeto detectado (apenas com confiança ≥ 0.6) e exibe as imagens com as caixas desenhadas.

## 📊 Modelo treinado

O arquivo de pesos (`best.pt`) não está incluído neste repositório devido ao tamanho.

## 📌 Observações

Este projeto foi desenvolvido como estudo prático de detecção de objetos com YOLO, explorando desde a preparação do dataset até o ajuste de hiperparâmetros para treinamento em ambientes sem GPU dedicada.

## 📄 Licença

Este projeto está sob a licença MIT.
