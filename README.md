# Knowledge Graph using only LLM

This project demonstrates the creation of a Knowledge Graph using Large Language Models (LLMs). It includes tools for scraping data, generating embeddings, and visualizing relationships in a graph structure.

## Features
- **Data Scraping**: Extract data from various sources.
- **Embeddings**: Generate vector embeddings for textual data.
- **Knowledge Graph**: Build and visualize relationships between entities.
- **LLM Integration**: Utilize LLMs for natural language processing tasks.

## Prerequisites
- Python 3.8 or higher
- pip (Python package manager)
- Anaconda (optional, for managing environments)

## Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/your-repo/KnowledgeGraphusingonlyLLM.git
   ```
2. Navigate to the project directory:
   ```bash
   cd KnowledgeGraphusingonlyLLM
   ```
3. Create and activate a virtual environment (optional but recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
1. Configure the project settings in `config.py`.
2. Run the main application:
   ```bash
   python app.py
   ```
3. To scrape data, use the `scraper.py` module:
   ```bash
   python scraper.py --source <source_url>
   ```
4. Generate embeddings for your data:
   ```bash
   python embeddings.py --input data/input.txt --output data/embeddings.json
   ```
5. Visualize the knowledge graph:
   ```bash
   python graph_visualizer.py --graph data/graph.json
   ```

## Project Structure
- `app.py`: Main entry point for the application.
- `scraper.py`: Handles data scraping.
- `embeddings.py`: Generates vector embeddings.
- `knowledge_graph.py`: Builds the knowledge graph.
- `graph_visualizer.py`: Visualizes the graph.
- `utils.py`: Utility functions.
- `config.py`: Configuration settings for the project.
- `requirements.txt`: List of dependencies.


## Acknowledgments
- Inspired by advancements in Large Language Models.
- Special thanks to the open-source community for providing valuable tools and libraries.
