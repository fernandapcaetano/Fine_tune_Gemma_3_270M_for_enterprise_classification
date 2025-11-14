# Fine-Tuning Gemma 3 270M para Classificação de Empresas

Este projeto demonstra como realizar o **fine-tuning do modelo Gemma 3 270M** com foco na tarefa de **classificação de empresas com base no nome** — útil para categorização de transações bancárias ou sistemas de análise empresarial.

A abordagem utiliza **QLoRA (Quantized Low-Rank Adaptation)** para permitir o treinamento eficiente mesmo em hardware limitado, aproveitando a biblioteca **TRL (Transformer Reinforcement Learning)** e os recursos do **Hugging Face Hub**.

---

## 🚀 Objetivo

O objetivo é treinar um modelo leve e rápido, capaz de identificar categorias empresariais a partir de uma simples entrada de texto (nome da empresa).  
Com o uso de QLoRA, o modelo de 270M parâmetros pode ser ajustado em poucos minutos usando apenas uma GPU T4 gratuita do Google Colab.

---

## 🧩 Tecnologias utilizadas

- **Gemma 3 270M Instruct**
- **QLoRA** com quantização em 4 bits (BitsAndBytes)
- **Transformers** (Hugging Face)
- **TRL (SFTTrainer)**
- **PEFT (LoRA)**
- **TensorBoard**
- **Google Colab**
- **Hugging Face Hub**

---

## 🟦 Estrutura do Notebook

O notebook realiza:

1. Configuração do ambiente no Google Colab  
2. Carregamento e pré-processamento do dataset  
3. Avaliação inicial do modelo base  
4. Configuração de quantização e LoRA  
5. Treinamento via QLoRA  
6. Salvamento e mesclagem dos adaptadores  
7. Teste comparativo entre modelo base e modelo treinado  
8. Publicação no Hugging Face Hub  

---

## 💻 Execução no Google Colab

Este projeto foi **planejado especificamente para ser executado no Google Colab**, utilizando:

- GPU padrão do Colab (T4 de preferência)  
- Armazenamento temporário do Colab  
- Segredos via `userdata.get()` para tokens do Hugging Face  
- Caminhos absolutos como `/content/...`

---

## ⚠️ Rodando em máquina local
Se você optar por executar o notebook localmente, alguns ajustes serão necessários:
### 🔧 Caminhos de diretórios
Substitua os diretórios padrão do Colab, como:
- /content/myemoji-gemma-adapters/
- /content/myemoji-gemma-merged/
- /content/data/...
por caminhos locais, por exemplo:
- ./models/myemoji-gemma-adapters/
- ./models/myemoji-gemma-merged/
- ./data/...

### 🔑 Tokens e autenticação
O Colab utiliza:

```python
from google.colab import userdata
hf_token = userdata.get('HF_TOKEN')
```

Em execução local, use:

```python
from huggingface_hub import login
login("<SEU_TOKEN>")
```

ou configure a variável de ambiente:
```python
export HF_TOKEN="seu_token_aqui"
```

### 🖥️ GPU e drivers
#### Para melhor desempenho:
- Instale CUDA/CuDNN compatíveis com sua GPU
- Certifique-se de que PyTorch está instalado com suporte CUDA
- Confirme que BitsAndBytes funciona em seu hardware

## 📦 Publicação no Hugging Face Hub
### O notebook inclui uma etapa final que faz upload:
- Do modelo mesclado (base + LoRA)
- Do tokenizador
- Do Model Card
- Facilitando reutilização e deploy.

## 📚 Dataset
- O dataset utilizado está nesse link: https://www.kaggle.com/datasets/charanpuvvala/company-classification Baixe ele e salve na pasta /content/data/ com o nome classification-dataset-v1.csv
### O dataset usado deve conter colunas:
- company_name
- Category

Sendo convertido no formato de mensagens para fins de SFT.

## 📈 Resultados

Após o treinamento, o modelo:

Apresenta melhor capacidade de classificar empresas

Gera respostas mais coerentes e aderentes ao domínio

Supera o modelo base em precisão e relevância das categorias

## 📜 Licença

Este projeto utiliza modelos Gemma, que requerem aceitação prévia da licença no Hugging Face.

## 🧑‍💻 Autor

Projeto desenvolvido como demonstração prática de fine-tuning leve e eficiente usando Gemma + QLoRA.