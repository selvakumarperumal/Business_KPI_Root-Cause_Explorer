from haystack_integrations.components.embedders.amazon_bedrock import (
    AmazonBedrockDocumentEmbedder, AmazonBedrockTextEmbedder
)
from haystack_integrations.components.generators.amazon_bedrock import AmazonBedrockGenerator

from haystack import Document, Pipeline
from haystack.components.builders import PromptBuilder
from haystack.components.writers import DocumentWriter
from haystack.components.preprocessors.document_cleaner import DocumentCleaner
from haystack.components.preprocessors.document_splitter import DocumentSplitter
from haystack.utils import Secret

from dotenv import load_dotenv
from pydantic_settings import BaseSettings

from neo4j_haystack.document_stores import Neo4jDocumentStore
from neo4j_haystack.components.neo4j_retriever import Neo4jEmbeddingRetriever

# Load environment variables from a .env file
load_dotenv("./.env", override=True)

class APIConfig(BaseSettings):
    NEO4J_URI: str
    NEO4J_USERNAME: str
    NEO4J_PASSWORD: str
    NEO4J_DATABASE: str
    AURA_INSTANCEID: str

    AWS_ACCESS_KEY_ID: str
    AWS_SECRET_ACCESS_KEY: str
    AWS_DEFAULT_REGION: str

    BEDROCK_MODEL_NAME: str
    BEDROCK_EMBEDDING_MODEL_NAME: str
    # If true, the Neo4j vector index will be recreated when its dimension doesn't match
    # the selected embedder. WARNING: recreating the index will remove existing indexed documents.
    RECREATE_INDEX_ON_DIM_MISMATCH: bool = True

config = APIConfig()

# Initialize Neo4j Document Store

# Initialize Amazon Bedrock Embedders (used to determine embedding dimension)
text_embedder = AmazonBedrockTextEmbedder(
    model=config.BEDROCK_EMBEDDING_MODEL_NAME,
    aws_access_key_id=Secret.from_token(config.AWS_ACCESS_KEY_ID),
    aws_secret_access_key=Secret.from_token(config.AWS_SECRET_ACCESS_KEY),
    aws_region_name=Secret.from_token(config.AWS_DEFAULT_REGION)
)

# Determine the embedding dimension produced by the model and use that for the
# Neo4j vector index. This avoids the common failure where the store index was
# created with a different size (default 768) while the model produces e.g. 1024.
sample_embedding = text_embedder.run(text="detect-dim")
EMBEDDING_DIM = len(sample_embedding["embedding"]) if sample_embedding and sample_embedding.get("embedding") else None

if EMBEDDING_DIM is None:
    raise RuntimeError("Could not determine embedding dimension from the embedder; aborting initialization.")

# Initialize Neo4j Document Store with dynamic embedding dimension so the index
# matches the model being used. By default we won't recreate an existing index
# (since that will remove existing data); set RECREATE_INDEX_ON_DIM_MISMATCH in
# env to enable auto-recreate when an incompatible index already exists.
document_store = Neo4jDocumentStore(
    url=config.NEO4J_URI,
    username=config.NEO4J_USERNAME,
    password=config.NEO4J_PASSWORD,
    database=config.NEO4J_DATABASE,
    index="business_kpi_docs",
    embedding_dim=EMBEDDING_DIM,
    recreate_index=config.RECREATE_INDEX_ON_DIM_MISMATCH,
)

# If a vector index already exists but with a different dimension than the
# model produces, inform the user (or recreate if configured).
existing_index = document_store.neo4j_client.retrieve_vector_index(
    document_store.index, document_store.node_label, document_store.embedding_field
)
if existing_index and existing_index.dimensions != EMBEDDING_DIM:
    msg = (
        f"Detected a mismatch between Neo4j index dims ({existing_index.dimensions}) "
        f"and the embedding model output ({EMBEDDING_DIM}).\n"
        "Solutions: either re-index your documents using the same model you are querying with, "
        "or set the environment variable RECREATE_INDEX_ON_DIM_MISMATCH=true to recreate the index "
        "(WARNING: this will delete and re-create the index and remove existing documents in it)."
    )
    # If user explicitly asked to recreate index we already set recreate_index; in that
    # case the constructor will have recreated the index and dimensions should match.
    raise RuntimeError(msg)

# Initialize Amazon Bedrock Embedders
text_embedder = AmazonBedrockTextEmbedder(
    model=config.BEDROCK_EMBEDDING_MODEL_NAME,
    aws_access_key_id=Secret.from_token(config.AWS_ACCESS_KEY_ID),
    aws_secret_access_key=Secret.from_token(config.AWS_SECRET_ACCESS_KEY),
    aws_region_name=Secret.from_token(config.AWS_DEFAULT_REGION)
)

document_embedder = AmazonBedrockDocumentEmbedder(
    model=config.BEDROCK_EMBEDDING_MODEL_NAME,
    aws_access_key_id=Secret.from_token(config.AWS_ACCESS_KEY_ID),
    aws_secret_access_key=Secret.from_token(config.AWS_SECRET_ACCESS_KEY),
    aws_region_name=Secret.from_token(config.AWS_DEFAULT_REGION),
)

document_writer = DocumentWriter(document_store=document_store)

# Define indexing pipeline
indexing_pipeline = Pipeline()

indexing_pipeline.add_component(
    instance=DocumentCleaner(remove_empty_lines=True, remove_extra_whitespaces=True),
    name="document_cleaner"
)

indexing_pipeline.add_component(
    instance=DocumentSplitter(split_length=1000, split_by="period"),
    name="document_splitter"
)

indexing_pipeline.add_component(
    instance=document_embedder,
    name="document_embedder"
)

indexing_pipeline.add_component(
    instance=document_writer,
    name="document_writer"
)

indexing_pipeline.connect("document_cleaner", "document_splitter")
indexing_pipeline.connect("document_splitter", "document_embedder")
indexing_pipeline.connect("document_embedder", "document_writer")

# read documents from a text file
with open("kpi_report.txt", "r") as file:
    raw_document = file.read()

document = Document(content=raw_document)

# Run indexing pipeline
indexing_pipeline.run(data={"documents": [document]})


# RAG Pipeline
rag_pipeline = Pipeline()

retriever = Neo4jEmbeddingRetriever(
    document_store=document_store,
    top_k=3,
)

generator = AmazonBedrockGenerator(
    model=config.BEDROCK_MODEL_NAME,
    aws_access_key_id=Secret.from_token(config.AWS_ACCESS_KEY_ID),
    aws_secret_access_key=Secret.from_token(config.AWS_SECRET_ACCESS_KEY),
    aws_region_name=Secret.from_token(config.AWS_DEFAULT_REGION),
    max_length=1024,
    temperature=0.7,
)

template = """
    You are a Business Intelligence expert capable of finding root causes for KPI changes.
    Use the following context retrieved from business logs, reports, and finance documents to answer the question.
    Look for causal links between Operational Events (like outages, errors) and KPIs (Churn, MRR).

    Context:
    {% for doc in documents %}
        Source: {{ doc.meta['type'] }}
        Content: {{ doc.content }}
    {% endfor %}

    Question: {{ question }}

    Answer:
    """

prompt_builder = PromptBuilder(
    template=template,
    required_variables=["documents", "question"]
)

rag_pipeline.add_component(
    instance=text_embedder,
    name="text_embeder"
)

rag_pipeline.add_component(
    instance=retriever,
    name="retriever"
)

rag_pipeline.add_component(
    instance=prompt_builder,
    name="prompt_builder"
)

rag_pipeline.add_component(
    instance=generator,
    name="generator"
)

rag_pipeline.connect("text_embeder.embedding", "retriever.query_embedding")
rag_pipeline.connect("retriever.documents", "prompt_builder.documents")
rag_pipeline.connect("prompt_builder.prompt", "generator.prompt")

# Example query
query = "What caused the spike in customer churn in March 2024?"

# Run RAG pipeline
result = rag_pipeline.run(
{
    "text_embeder": {
        "text": query
    },
    "prompt_builder": {
        "question": query
    }
}
)

print("Answer:")
print(result["generator"]["replies"])

