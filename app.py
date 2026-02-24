"""
RAG Chatbot with Knowledge Graph - Streamlit Application
"""

import streamlit as st
import os

import time

# Import custom modules
import scraper
import vector_store
import knowledge_graph
import llm_handler
import graph_visualizer
import utils
import config


# Page configuration
st.set_page_config(
    page_title="RAG Chatbot with Knowledge Graph and VectorDB ",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Initialize session state
def init_session_state():
    """Initialize session state variables"""
    if 'current_url' not in st.session_state:
        st.session_state.current_url = None
    
    if 'scraped_data' not in st.session_state:
        st.session_state.scraped_data = None
    
    if 'knowledge_graph' not in st.session_state:
        st.session_state.knowledge_graph = None
    
    if 'kg_stats' not in st.session_state:
        st.session_state.kg_stats = None
    
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    
    if 'total_tokens_used' not in st.session_state:
        st.session_state.total_tokens_used = {
            'input': 0,
            'output': 0,
            'total': 0
        }
    
    if 'collection_name' not in st.session_state:
        st.session_state.collection_name = None
    
    # Session ID for LLM conversation memory
    if 'llm_session_id' not in st.session_state:
        import uuid
        st.session_state.llm_session_id = str(uuid.uuid4())
    
    # New state variables for two-step workflow
    if 'discovered_pages' not in st.session_state:
        st.session_state.discovered_pages = None
    
    if 'selected_page_urls' not in st.session_state:
        st.session_state.selected_page_urls = []
    
    if 'discovery_complete' not in st.session_state:
        st.session_state.discovery_complete = False


# Main title
def render_header():
    """Render application header"""
    st.title("🤖 RAG Chatbot with Knowledge Graph")
    st.markdown("""
    This application scrapes a website, creates embeddings, builds a knowledge graph,
    and allows you to chat with the content using AI.
    """)
    st.divider()


# Sidebar
def render_sidebar():
    """Render sidebar with information"""
    with st.sidebar:
        st.header("ℹ️ About")
        st.markdown("""
        **Features:**
        - 🌐 Web scraping with BeautifulSoup
        - 🔢 Embeddings with HuggingFace (Free!)
        - 💾 Vector storage with ChromaDB
        - 🧠 Knowledge graph extraction
        - 💬 Chat with Groq AI (Free!)
        - 📊 Token usage tracking
        """)
        
        st.divider()
        
        # Display current status
        st.header("📌 Current Status")
        if st.session_state.current_url:
            st.success(f"**Website:** {utils.extract_domain(st.session_state.current_url)}")
            
            if st.session_state.scraped_data:
                num_chunks = st.session_state.scraped_data.get('total_chunks', 0)
                st.info(f"**Chunks:** {num_chunks}")
            
            if st.session_state.knowledge_graph:
                num_nodes = st.session_state.knowledge_graph.number_of_nodes()
                num_edges = st.session_state.knowledge_graph.number_of_edges()
                st.info(f"**Entities:** {num_nodes}\n\n**Relations:** {num_edges}")
        else:
            st.warning("No website loaded yet")
        
        st.divider()
        
        # Token usage
        st.header("🎯 Total Token Usage")
        tokens = st.session_state.total_tokens_used
        st.metric("Input Tokens", f"{tokens['input']:,}")
        st.metric("Output Tokens", f"{tokens['output']:,}")
        st.metric("Total Tokens", f"{tokens['total']:,}")


# Tab 1: Scrape & Index
def render_scrape_tab():
    """Render scraping and indexing tab"""
    st.header("🌐 Step 1: Scrape & Index Website")

    if not config.GROQ_API_KEY:
        st.error("❌ GROQ_API_KEY is not set. Add it to your environment to enable the chatbot.")
        return
    
    # URL input
    url = st.text_input(
        "Enter Website URL:",
        placeholder="https://example.com",
        help="Enter the full URL including https://"
    )

    max_pages = st.number_input(
        "Max pages to discover:",
        min_value=1,
        max_value=100,
        value=int(config.MAX_PAGES),
        step=1,
        help="Maximum number of pages to discover during crawling."
    )

    force_rescrape = st.checkbox(
        "Re-scrape even if data exists",
        value=False,
        help="Skip crawl/embedding when vector data already exists unless this is checked."
    )
    
    # Buttons for discovery and reset
    col1, col2, col3 = st.columns([1, 1, 2])
    
    with col1:
        discover_button = st.button("🔍 Discover Pages", type="primary", use_container_width=True)
    
    with col2:
        if st.button("🔄 Reset", use_container_width=True):
            # Reset session state
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            init_session_state()
            st.rerun()
    
    # Step 1: Discover pages
    if discover_button and url:
        if not utils.validate_url(url):
            st.error("❌ Invalid URL format. Please enter a valid URL.")
            return
        
        try:
            # Check if data already exists
            vs = vector_store.get_vector_store()
            collection_exists = vs.collection_exists(url)

            if collection_exists and not force_rescrape:
                st.success(f"Found existing data for {url}")
                st.session_state.collection_name = vs.get_collection(url)
                st.session_state.current_url = url
                graph, graph_file = knowledge_graph.load_knowledge_graph_from_url(url)
                if graph is not None:
                    st.session_state.knowledge_graph = graph
                    st.session_state.kg_file = graph_file
                    builder = knowledge_graph.KnowledgeGraphBuilder()
                    builder.graph = graph
                    st.session_state.kg_stats = builder.get_graph_stats()
                    st.info("Loaded existing vector data and knowledge graph.")
                else:
                    st.session_state.knowledge_graph = None
                    st.session_state.kg_stats = None
                    st.info("Using existing vector data. Knowledge graph not found.")
                return

            # Discover pages without scraping
            with st.spinner(f"🔍 Discovering pages on {utils.extract_domain(url)}..."):
                web_scraper = scraper.WebScraper()
                discovered_pages = web_scraper.discover_all_pages(url, max_pages=max_pages)
                
                if not discovered_pages:
                    st.error("❌ Failed to discover any pages.")
                    return
                
                # Store discovered pages in session state
                st.session_state.discovered_pages = discovered_pages
                st.session_state.current_url = url
                st.session_state.discovery_complete = True
                
                # Pre-select all successful pages by default
                st.session_state.selected_page_urls = [
                    page['url'] for page in discovered_pages if page.get('success', False)
                ]
                
                st.success(f"✅ Discovered {len(discovered_pages)} pages!")
                st.rerun()
                
        except Exception as e:
            st.error(f"❌ Error during discovery: {str(e)}")
            st.exception(e)
    
    # Step 2: Display discovered pages with checkboxes
    if st.session_state.discovery_complete and st.session_state.discovered_pages:
        st.divider()
        st.subheader("📋 Select Pages to Scrape")
        
        discovered = st.session_state.discovered_pages
        successful_pages = [p for p in discovered if p.get('success', False)]
        
        st.info(f"📊 Discovered **{len(discovered)}** pages ({len(successful_pages)} successful)")
        
        # Select all / Deselect all buttons
        col1, col2 = st.columns(2)
        with col1:
            if st.button("✅ Select All", use_container_width=True):
                st.session_state.selected_page_urls = [p['url'] for p in successful_pages]
                st.rerun()
        with col2:
            if st.button("❌ Deselect All", use_container_width=True):
                st.session_state.selected_page_urls = []
                st.rerun()
        
        st.divider()
        
        # Display pages with checkboxes
        st.write("**Available Pages:**")
        
        # Create checkboxes for each page
        for page in successful_pages:
            page_url = page['url']
            page_name = page.get('page_name', 'unknown')
            page_title = page.get('title', 'No title')
            
            # Checkbox state
            is_selected = page_url in st.session_state.selected_page_urls
            
            # Display checkbox
            checkbox = st.checkbox(
                f"**{page_name}** - {page_title}",
                value=is_selected,
                key=f"checkbox_{page_url}",
                help=page_url
            )
            
            # Update selection
            if checkbox and page_url not in st.session_state.selected_page_urls:
                st.session_state.selected_page_urls.append(page_url)
            elif not checkbox and page_url in st.session_state.selected_page_urls:
                st.session_state.selected_page_urls.remove(page_url)
        
        st.divider()
        
        # Display selection summary
        num_selected = len(st.session_state.selected_page_urls)
        st.info(f"📌 **{num_selected}** pages selected for scraping")
        
        # Step 3: Scrape selected pages
        if num_selected > 0:
            if st.button("🚀 Scrape Selected Pages", type="primary", use_container_width=True):
                try:
                    # Create progress placeholder
                    progress_placeholder = st.empty()

                    # Step 1: Scrape selected pages
                    with progress_placeholder.container():
                        st.info(f"📡 Step 1/5: Scraping {num_selected} selected pages...")
                        progress_bar = st.progress(0)
                    
                    web_scraper = scraper.WebScraper()
                    scraped_pages = web_scraper.scrape_specific_pages(st.session_state.selected_page_urls)
                    
                    # Chunk the content
                    for page in scraped_pages:
                        if page.get('success') and page.get('content'):
                            chunks = utils.chunk_text(
                                page['content'],
                                chunk_size=config.CHUNK_SIZE,
                                overlap=config.CHUNK_OVERLAP
                            )
                            page['chunks'] = chunks
                            page['num_chunks'] = len(chunks)
                        else:
                            page['chunks'] = []
                            page['num_chunks'] = 0
                    
                    # Store scraped data
                    result = {
                        'base_url': st.session_state.current_url,
                        'total_pages': len(scraped_pages),
                        'successful_pages': sum(1 for p in scraped_pages if p['success']),
                        'failed_pages': sum(1 for p in scraped_pages if not p['success']),
                        'total_chunks': sum(p['num_chunks'] for p in scraped_pages),
                        'pages': scraped_pages
                    }
                    
                    st.session_state.scraped_data = result
                    
                    if result.get("total_pages", 0) == 0:
                        st.error("❌ Failed to scrape selected pages.")
                        return
                    
                    # Step 2: Prepare embeddings
                    with progress_placeholder.container():
                        st.info("🔢 Step 2/5: Preparing embeddings...")
                        progress_bar.progress(20)
                    
                    pages = result['pages']
                    chunks = []
                    metadatas = []
                    for page in pages:
                        if not page.get('success') or not page.get('chunks'):
                            continue
                        page_url = page.get('url')
                        page_title = page.get('title')
                        page_metadata = page.get('metadata') or {}
                        for idx, chunk in enumerate(page['chunks']):
                            chunks.append(chunk)
                            item = {
                                "url": page_url,
                                "title": page_title,
                                "chunk_index": idx
                            }
                            for key, value in page_metadata.items():
                                if value is not None:
                                    item[key] = value
                            metadatas.append(item)
                    
                    # Step 3: Store in vector database
                    with progress_placeholder.container():
                        st.info("💾 Step 3/5: Storing in vector database...")
                        progress_bar.progress(40)
                    
                    vs = vector_store.get_vector_store()
                    collection_exists = vs.collection_exists(st.session_state.current_url)
                    
                    if collection_exists:
                        vs.delete_collection(st.session_state.current_url)

                    collection_name = vs.create_collection(st.session_state.current_url)
                    vs.store_embeddings(
                        chunks,
                        st.session_state.current_url,
                        {"site": utils.extract_domain(st.session_state.current_url), "pages": result.get("total_pages", 0)},
                        metadatas=metadatas
                    )
                    st.session_state.collection_name = collection_name
                    
                    # Step 4: Build knowledge graph
                    with progress_placeholder.container():
                        st.info("🧠 Step 4/5: Building knowledge graph...")
                        progress_bar.progress(60)
                    
                    # Ensure KG directory exists
                    os.makedirs(config.KG_STORAGE_PATH, exist_ok=True)
                    
                    kg, kg_file = knowledge_graph.build_knowledge_graph_from_chunks(
                        chunks,
                        st.session_state.current_url,
                        max_chunks=config.KG_MAX_CHUNKS
                    )
                    st.session_state.knowledge_graph = kg
                    st.session_state.kg_file = kg_file
                    
                    # Get graph stats
                    builder = knowledge_graph.KnowledgeGraphBuilder()
                    builder.graph = kg
                    st.session_state.kg_stats = builder.get_graph_stats()
                    
                    # Step 5: Complete
                    with progress_placeholder.container():
                        st.info("✅ Step 5/5: Finalizing...")
                        progress_bar.progress(100)
                    
                    time.sleep(0.5)
                    progress_placeholder.empty()
                    
                    # Display success
                    st.success("✅ Selected pages processed successfully!")
                    
                    # Display summary
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Chunks Created", result['total_chunks'])
                    
                    with col2:
                        st.metric("Entities Found", kg.number_of_nodes())
                    
                    with col3:
                        st.metric("Relationships", kg.number_of_edges())
                    
                    st.balloons()
                    
                except Exception as e:
                    st.error(f"❌ Error during processing: {str(e)}")
                    st.exception(e)
        else:
            st.warning("⚠️ Please select at least one page to scrape.")
    
    # Display current data if available
    if st.session_state.scraped_data:
        st.divider()
        st.subheader("📄 Scraped Content Summary")
        
        data = st.session_state.scraped_data
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.write(f"**Base URL:** {data['base_url']}")
            st.write(f"**Domain:** {utils.extract_domain(data['base_url'])}")

        with col2:
            st.write(f"**Total Pages:** {data['total_pages']}")
            st.write(f"**Successful Pages:** {data['successful_pages']}")

        with col3:
            st.write(f"**Failed Pages:** {data['failed_pages']}")
            st.write(f"**Total Chunks:** {data['total_chunks']}")

        # Show first chunk preview from the first successful page
        with st.expander("📖 Preview First Chunk"):
            preview = None
            for page in data['pages']:
                if page.get('success') and page.get('chunks'):
                    preview = page['chunks'][0]
                    break
            if preview:
                st.write(preview)
            else:
                st.write("No chunks available for preview.")


# Tab 2: Chat
def render_chat_tab():
    """Render chat interface tab"""
    st.header("💬 Chat with Website Content")
    
    if not st.session_state.current_url:
        st.warning("⚠️ Please scrape a website first in the 'Scrape & Index' tab.")
        return

    if not config.GROQ_API_KEY:
        st.error("❌ GROQ_API_KEY is not set. Add it to your environment to enable chat.")
        return
    
    # Top section with info and controls
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.info(f"💬 Chatting about: **{utils.extract_domain(st.session_state.current_url)}**")
    
    with col2:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            # Clear LLM conversation memory
            handler = llm_handler.get_groq_handler()
            handler.clear_session(st.session_state.llm_session_id)
            st.rerun()
    
    # Chat interface
    chat_container = st.container()
    
    # Display chat history
    with chat_container:
        for i, message in enumerate(st.session_state.chat_history):
            with st.chat_message(message["role"]):
                st.write(message["content"])
                
                # Show token usage for assistant messages
                if message["role"] == "assistant" and "token_usage" in message:
                    with st.expander("📊 Token Usage"):
                        tokens = message["token_usage"]
                        col1, col2, col3 = st.columns(3)
                        col1.metric("Input", f"{tokens['input_tokens']:,}")
                        col2.metric("Output", f"{tokens['output_tokens']:,}")
                        col3.metric("Total", f"{tokens['total_tokens']:,}")
    
    # Chat input
    query = st.chat_input("Ask a question about the website...")
    
    if query:
        should_rerun = False
        # Add user message to history
        st.session_state.chat_history.append({
            "role": "user",
            "content": query
        })
        
        # Display user message
        with st.chat_message("user"):
            st.write(query)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("🤔 Thinking..."):
                try:
                    # Get vector store
                    vs = vector_store.get_vector_store()
                    
                    # Get or create collection
                    if not st.session_state.collection_name:
                        collection_name = vs.get_collection(st.session_state.current_url)
                        st.session_state.collection_name = collection_name
                    
                    # Search similar chunks
                    search_results = vs.search_similar(query, top_k=config.TOP_K_RESULTS)
                    
                    # Extract relevant chunks
                    relevant_chunks = search_results['documents']
                    
                    # Combine chunks into context
                    context = "\n\n".join([f"[Chunk {i+1}]\n{chunk}" 
                                          for i, chunk in enumerate(relevant_chunks)])

                    # Add KG facts based on entities from the retrieved chunks
                    kg_context = ""
                    if relevant_chunks and st.session_state.knowledge_graph:
                        try:
                            if "kg_builder" not in st.session_state:
                                st.session_state.kg_builder = knowledge_graph.KnowledgeGraphBuilder()

                            builder = st.session_state.kg_builder
                            entity_text = "\n\n".join(relevant_chunks)
                            entities = builder.extract_entities(f"{query}\n{entity_text}")
                            entity_names = [ent["text"] for ent in entities]

                            if entity_names:
                                facts = []
                                
                                # STRATEGY 1: Use local NetworkX graph (fast, no API calls)
                                if config.KG_USE_LOCAL_GRAPH:
                                    facts = knowledge_graph.fetch_related_facts_from_local_graph(
                                        st.session_state.knowledge_graph,
                                        entity_names,
                                        limit=50
                                    )
                                
                                # STRATEGY 2: Use Neo4j (if enabled and local didn't work)
                                if not facts and config.NEO4J_ENABLED:
                                    try:
                                        store = knowledge_graph.Neo4jGraphStore(
                                            config.NEO4J_URI,
                                            config.NEO4J_USER,
                                            config.NEO4J_PASSWORD
                                        )
                                        try:
                                            facts = store.fetch_related_facts(entity_names, limit=50)
                                        finally:
                                            store.close()
                                    except Exception as e:
                                        print(f"Neo4j query failed, using local graph: {e}")

                                if facts:
                                    facts_lines = [
                                        f"{fact['source']} --{fact['relation']}--> {fact['target']}"
                                        for fact in facts
                                    ]
                                    kg_context = "Graph facts:\n" + "\n".join(
                                        f"- {line}" for line in facts_lines
                                    )
                        except Exception as e:
                            print(f"KG context extraction error: {e}")
                            kg_context = ""

                    if kg_context:
                        context = f"{context}\n\n{kg_context}"
                    
                    # Generate response with Groq (with conversation memory)
                    handler = llm_handler.get_groq_handler()
                    result = handler.generate_response(
                        query, 
                        context, 
                        session_id=st.session_state.llm_session_id
                    )
                    if not result['response']:
                        st.error("Model returned an empty response. Try refreshing the key or checking quota.")
                    
                    if result['success']:
                        response = result['response']

                        token_usage = result['token_usage']
                        
                        # Display response
                        st.write(response)
                        
                        # Update total token usage
                        st.session_state.total_tokens_used['input'] += token_usage['input_tokens']
                        st.session_state.total_tokens_used['output'] += token_usage['output_tokens']
                        st.session_state.total_tokens_used['total'] += token_usage['total_tokens']
                        
                        # Show token usage
                        with st.expander("📊 Token Usage"):
                            col1, col2, col3 = st.columns(3)
                            col1.metric("Input", f"{token_usage['input_tokens']:,}")
                            col2.metric("Output", f"{token_usage['output_tokens']:,}")
                            col3.metric("Total", f"{token_usage['total_tokens']:,}")
                        
                        # Add to history
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": response,
                            "token_usage": token_usage
                        })
                        should_rerun = True
                    else:
                        error_msg = f"❌ Error generating response: {result['error']}"
                        st.error(error_msg)
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": error_msg
                        })
                
                except Exception as e:
                    error_msg = f"❌ Error: {str(e)}"
                    st.error(error_msg)
                    st.exception(e)
        
        if should_rerun:
            st.rerun()


# Tab 3: Knowledge Graph
def render_kg_tab():
    """Render knowledge graph visualization tab"""
    st.header("🕸️ Knowledge Graph Visualization")
    
    if not st.session_state.knowledge_graph:
        st.warning("⚠️ Please scrape a website first to generate a knowledge graph.")
        return
    
    # Display stats
    if st.session_state.kg_stats:
        stats = st.session_state.kg_stats
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Entities", stats['num_nodes'])
        col2.metric("Relationships", stats['num_edges'])
        
        col4.metric("Connected", "Yes" if stats['is_connected'] else "No")
        
        st.divider()
        
        # Display entity types
        st.subheader("📊 Entity Type Distribution")
        entity_types = stats['entity_types']
        
        cols = st.columns(len(entity_types))
        for i, (entity_type, count) in enumerate(sorted(entity_types.items(), 
                                                        key=lambda x: x[1], 
                                                        reverse=True)):
            cols[i].metric(entity_type, count)
        
        st.divider()
        
        # Top entities
        st.subheader("🌟 Most Mentioned Entities")
        top_entities = stats['top_entities']
        
        for i, (entity, count) in enumerate(top_entities[:10], 1):
            st.write(f"{i}. **{entity}** - {count} mentions")
    
    st.divider()
    
    # Visualize graph
    st.subheader("🎨 Interactive Knowledge Graph")
    
    if st.button("🔄 Generate Visualization", type="primary"):
        with st.spinner("Creating interactive graph..."):
            try:
                # Create temporary directory for graph
                graph_dir = "./temp_graphs"
                os.makedirs(graph_dir, exist_ok=True)
                
                # Generate visualization
                visualizer = graph_visualizer.GraphVisualizer()
                graph_path = os.path.join(graph_dir, "knowledge_graph.html")
                visualizer.create_interactive_graph(
                    st.session_state.knowledge_graph,
                    graph_path
                )
                
                # Display legend
                legend_html = visualizer.create_legend_html()
                st.markdown(legend_html, unsafe_allow_html=True)
                
                st.divider()
                
                # Read and display HTML
                with open(graph_path, 'r', encoding='utf-8') as f:
                    html_content = f.read()
                
                # Display in iframe
                st.components.v1.html(html_content, height=800, scrolling=True)
                
                st.success("✅ Interactive graph generated! You can drag nodes and explore relationships.")
                
            except Exception as e:
                st.error(f"❌ Error generating visualization: {str(e)}")
                st.exception(e)


# Main app
def main():
    """Main application function"""
    # Initialize session state
    init_session_state()
    
    # Render header
    render_header()
    
    # Render sidebar
    render_sidebar()
    
    # Create tabs
    tab1, tab2, tab3 = st.tabs([
        "🌐 Scrape & Index",
        "💬 Chat",
        "🕸️ Knowledge Graph"
    ])
    
    with tab1:
        render_scrape_tab()
    
    with tab2:
        render_chat_tab()
    
    with tab3:
        render_kg_tab()


if __name__ == "__main__":
    main()