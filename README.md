# Fine-tuning multimodale per la descrizione di personaggi D&D

Progetto universitario di Deep Learning: fine-tuning di **Qwen3.5-0.8B** per generare una breve descrizione testuale di un personaggio di Dungeons & Dragons a partire dalla sua immagine. Il modello viene addestrato a menzionare razza, genere e arma principale usando **LoRA** e quantizzazione a 4 bit. Al termine, le caption generate sono confrontate con quelle di riferimento usando BLEU e ROUGE.

## Struttura del progetto

```text
dnd_captioning/
  __main__.py       # avvio dell'intera pipeline
  config.py         # configurazione di modello, dataset e training
  data.py           # caricamento, esplorazione, filtro e split
  preprocessing.py  # prompt multimodali e preprocessing
  model.py          # caricamento Qwen quantizzato e configurazione LoRA
  training.py       # data collator e configurazione Trainer
  evaluation.py     # generazione caption e metriche BLEU/ROUGE
  visualization.py  # ispezione qualitativa delle predizioni
requirements.txt
Deep_Learning_Report.pdf
```

Il dataset e il checkpoint pre-addestrato vengono scaricati da Hugging Face durante l’esecuzione; non sono inclusi nel repository.

## Requisiti

- Python 3.12 (o una versione compatibile con le librerie utilizzate)
- GPU NVIDIA con supporto CUDA e memoria sufficiente per il modello e il training
- PyTorch installato con la build CUDA appropriata per il proprio sistema

### Installazione

1. Crea e attiva un ambiente virtuale Python.
2. Installa PyTorch selezionando la build compatibile con il sistema operativo e CUDA, seguendo le [istruzioni ufficiali](https://pytorch.org/get-started/locally/).
3. Dalla cartella principale del progetto, installa le altre dipendenze:

```bash
pip install -r requirements.txt
```

PyTorch è gestito separatamente in modo da non sostituire accidentalmente la build CUDA scelta. `bitsandbytes` e la quantizzazione a 4 bit richiedono un ambiente compatibile; il progetto è pensato per l’esecuzione su GPU NVIDIA.

## Esecuzione

Dalla cartella principale, con l’ambiente virtuale attivo:

```bash
python -m dnd_captioning
```

### Fasi della pipeline

1. Scarica ed esplora `0xJustin/Dungeons-and-Diffusion`; filtra le caption che contengono razza, genere e arma, quindi crea gli split train/validation/test.
2. Preprocessa immagini e prompt nel formato multimodale richiesto da Qwen.
3. Carica **Qwen3.5-0.8B** in 4 bit e configura gli adapter LoRA.
4. Addestra il modello con il set di training e valuta la loss sul set di validation.
5. Salva modello e processor in `qwen_caption_lora/`.
6. Genera caption sul test set, calcola BLEU/ROUGE e mostra esempi qualitativi.

Il training può richiedere tempo e risorse GPU; l’esecuzione scarica il dataset e il checkpoint del modello. Gli output di training e i pesi locali sono esclusi dal controllo versione tramite `.gitignore`.

## Relazione

La relazione del progetto è disponibile in `Deep_Learning_Report.pdf`.

## Riferimenti

- Dataset: [0xJustin/Dungeons-and-Diffusion](https://huggingface.co/datasets/0xJustin/Dungeons-and-Diffusion)
- Modello base: [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)
