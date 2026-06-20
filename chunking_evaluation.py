import os
import csv
import numpy as np
import chromadb
from dataset.dataset import load_dataset
from utils.my_log import logger, mdc
from tabulate import tabulate
from datasets import Dataset
from chunking.doc_cleaner import clean_doc

from langchain_ollama import OllamaEmbeddings

from ragas import evaluate
from utils.model_factories import  create_default_ragas_model, create_default_model
from ragas.metrics._context_precision import ContextPrecision
from ragas.metrics._context_recall import ContextRecall
from ragas.metrics._context_entities_recall import ContextEntityRecall
from ragas.metrics._faithfulness import Faithfulness

from chunking.chunk_fixed_length import run_fixed_size_chunking
from chunking.chunk_fixed_length_with_overlap import run_overlapping_chunking
from chunking.chunk_paragraph import run_paragraph_chunking
from chunking.chunk_recursive import run_recursive_chunking
from chunking.chunk_semantic import run_semantic_chunking_70, run_semantic_chunking_75, run_semantic_chunking_80, run_semantic_chunking_85, run_semantic_chunking_90
from chunking.chunk_sentence import run_advanced_sentence_chunking
from chunking.chunk_sliding_window import run_sliding_window
from chunking.chunk_agentic import run_agentic_chunking
from chunking.chunk_agentic_enrich import run_agentic_enrich_chunking

from page_index.pageindex_retriever import retrieve_dataset as retrieve_pageindex_dataset

from utils.MyEmbeddingFunction import MyEmbeddingFunction

files = [
    #("./test/CELEX_32006L0054_IT_TXT.pdf", "pi-cmn3q02a805ch0gpk1yqwpuri"),
    ("./test/CELEX_32006L0054_EN_TXT.pdf", "pi-cmn3p5efs00nhlfpka5hmmlto"),
]

# Metodi di chunking
# Keys are labels, Values are the actual function objects
chunking_strategies = {
    "Fixed Length Chunking": run_fixed_size_chunking,
    #"Fixed Length Chunking With Overlap": run_overlapping_chunking,
    #"Paragraph-based Chunking": run_paragraph_chunking,
    "Recursive Chunking": run_recursive_chunking,
    #"Semantic Chunking 0.70": run_semantic_chunking_70,
    "Semantic Chunking 0.75": run_semantic_chunking_75,
    # "Semantic Chunking 0.80": run_semantic_chunking_80,
    # "Semantic Chunking 0.85": run_semantic_chunking_85,
    # "Semantic Chunking 0.90": run_semantic_chunking_90,
    #"Sentence-based Chunking": run_advanced_sentence_chunking,
    #"Sliding Window Chunking": run_sliding_window,
    #"Agentic Chunking Phi3": process_agentic_phi3,
    #"Agentic Chunking llama3": process_agentic_llama3,
    "Agentic Chunking gpt-oss": run_agentic_chunking,
    "Agentic Enrich Chunking gpt-oss": run_agentic_enrich_chunking,?
    #"PageIndex": None,
}

# chunking_strategies = {
#     "Fixed Length Chunking": run_fixed_size_chunking
# }

# Assicurati di aver fatto 'ollama pull nomic-embed-text' nel terminale
embeddings = OllamaEmbeddings(model="snowflake-arctic-embed2")
#embeddings = OllamaEmbeddings(model="mxbai-embed-large")
answer_llm = create_default_model()
llm= create_default_ragas_model()

ollama_ef  = MyEmbeddingFunction(model="snowflake-arctic-embed2")

def retrieve_chunking_dataset(chunking_function, raw_text, is_eng, dataset):
    # Esegui il chunking
    logger.info(f"Performing chunking...")
    chunks = chunking_function(raw_text, is_eng=is_eng)

    contexts = []

    # chromadb
    chroma_client = chromadb.Client()

    try:
        chroma_client.delete_collection(name="chunked_document")
    except Exception:
        pass
    
    collection = chroma_client.create_collection(name="chunked_document", embedding_function=ollama_ef)
    collection.add(
        ids = [f"id{i}" for i in range(1, len(chunks) + 1)],
        documents = chunks
    )


    logger.info(f"Evaluating...")
    for query in dataset["question"]:
        # Per ogni domanda, cerchiamo i 3 pezzi più simili tra i tuoi chunk
        docs = collection.query(
            query_texts=[query],
            n_results=3
        )

        # Salviamo il testo dei pezzi trovati
        #contexts.append([d.page_content for d in docs])
        contexts.append(docs['documents'][0] if docs['documents'] else [])

    # Aggiungiamo i pezzi trovati al nostro dataset
    dataset["contexts"] = contexts
    dataset["retrieved_contexts"] = contexts

    return dataset

def evaluate_method(name, chunking_function, page_index_doc_id, raw_text, is_eng, dataset):
    
    if chunking_function == None:
        dataset = retrieve_pageindex_dataset(page_index_doc_id, dataset)
    else:
        dataset = retrieve_chunking_dataset(chunking_function, raw_text, is_eng, dataset)

    dataset["answer"]=[]

    for i in range(len(dataset["question"])):
        search_prompt = f"""
        Answer only based on provided context.
        Question: {dataset["question"][i]}
        Context: {dataset["contexts"][i]}
        """
        answer = answer_llm.invoke(search_prompt).text
        dataset["answer"].append(answer)

    # Valutazione
    dataset_finale = Dataset.from_dict(dataset)
    risultato = evaluate(
        dataset_finale, 
        embeddings=embeddings,
        metrics=[ContextPrecision(llm=llm), ContextRecall(llm=llm), ContextEntityRecall(llm=llm), Faithfulness(llm=llm)],
    )

    logger.info(risultato)
    return float(np.mean(risultato['context_precision'])), \
            float(np.mean(risultato['context_recall'])), \
            float(np.mean(risultato['context_entity_recall'])), \
            float(np.mean(risultato['faithfulness']))

for (file_name, page_index_doc_id) in files:
    with mdc(file_name=file_name):
        logger.info(f"Analysing file {file_name} [{page_index_doc_id}]")
        raw_text = clean_doc(file_name)
        is_eng = 'EN' in file_name

        if is_eng:
            golden_dataset = load_dataset("dataset/direttiva_2006_54_REAL_enriched_EN.yaml")
        else:
            golden_dataset = load_dataset("dataset/direttiva_2006_54_REAL_enriched.yaml")

        # Esegui benchmark
        table_data = []
        for name, chunking_function in chunking_strategies.items():
            with mdc(method=name):
                logger.info(f"Metodo {name}...")
                try:
                    precision, recall, entity_recall, faithfulness = evaluate_method(name, chunking_function, page_index_doc_id, raw_text, is_eng, golden_dataset)
                    table_data.append([name, f"{precision:.4f}", f"{recall:.4f}", f"{entity_recall:.4f}", f"{faithfulness:.4f}"])
                except Exception as e:
                    logger.exception("Failed, skipping")

        headers = ["Method", "Precision", "Recall","ContextEntitiesRecall", "Faithfulness"]
        print("\n" + tabulate(table_data, headers=headers, tablefmt="fancy_grid"))

        with open(file_name + '.csv', 'w', newline='') as csvfile:
            csvwriter = csv.writer(csvfile, quoting=csv.QUOTE_MINIMAL)
            csvwriter.writerow(headers)
            for row in table_data:
                csvwriter.writerow(row)