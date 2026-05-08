.PHONY: setup build-db run cli lint format

## Install dependencies
setup:
	pip install -r requirements.txt

## Build the FAISS vector store from PDFs in data/
build-db:
	python create_memory_for_llm.py

## Launch the Streamlit web UI
run:
	streamlit run medibot.py

## Run the CLI chatbot
cli:
	python connect_memory_with_llm.py

## Check code style
lint:
	flake8 *.py

## Auto-format code
format:
	black *.py
