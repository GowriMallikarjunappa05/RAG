import pandas as pd
import numpy as np
import re
import json
import streamlit as st
from typing import List, Dict, Tuple, Optional
import faiss
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from collections import Counter
import warnings
from datetime import datetime
import time
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import os
from dotenv import load_dotenv

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    BERT_MODEL = "all-MiniLM-L6-v2"
    GEMINI_MODEL = "gemini-1.5-flash"
    MAX_TEXT_LENGTH = 512
    TOP_K_RETRIEVAL = 5
    SIMILARITY_THRESHOLD = 0.4
    CACHE_DIR = Path(".cache")
    
    @classmethod
    def ensure_cache_dir(cls):
        cls.CACHE_DIR.mkdir(exist_ok=True)

config = Config()

# ============================================================================
# DATA PREPROCESSING
# ============================================================================

class TicketPreprocessor:
    """Enhanced preprocessing specifically for ticket data"""
    
    def __init__(self):
        self.common_words = set(['please', 'help', 'need', 'want', 'can', 'could', 'would', 'hello', 'hi', 'thanks', 'thank'])
        self.tech_keywords = {
            'vpn', 'access', 'password', 'login', 'account', 'email', 'hardware', 
            'software', 'network', 'printer', 'laptop', 'desktop', 'server',
            'application', 'system', 'database', 'security', 'backup'
        }
    
    def clean_ticket_text(self, text: str) -> str:
        """Clean and normalize ticket text with enhanced preprocessing"""
        if pd.isna(text) or not text:
            return ""
        text = str(text).lower().strip()
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\b(hr|it|vpn|api|sql|cpu|ram|ssd|hdd|ip|dns|dhcp|ssl|tls)\b', 
                     lambda m: m.group(0).upper(), text)
        text = re.sub(r'[^\w\s\-\.\,\!\?]', ' ', text)
        text = re.sub(r'\.{2,}', '.', text)
        words = text.split()[:config.MAX_TEXT_LENGTH]
        text = ' '.join(words)
        return text.strip()
    
    def extract_keywords(self, text: str) -> List[str]:
        """Extract relevant keywords from ticket text"""
        words = set(text.lower().split())
        return list(words.intersection(self.tech_keywords))
    
    def preprocess_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess the entire dataset with validation"""
        data = df.copy()
        required_cols = ['Document', 'Topic_group']
        missing_cols = [col for col in required_cols if col not in data.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        data['cleaned_text'] = data['Document'].apply(self.clean_ticket_text)
        data['keywords'] = data['cleaned_text'].apply(self.extract_keywords)
        data = data[data['cleaned_text'].str.len() > 10]
        data['ticket_id'] = range(len(data))
        data['Topic_group'] = data['Topic_group'].str.strip()
        data['text_length'] = data['cleaned_text'].str.len()
        data = data.drop_duplicates(subset=['cleaned_text'])
        print(f"Processed {len(data)} tickets across {data['Topic_group'].nunique()} categories")
        print(f"Average ticket length: {data['text_length'].mean():.1f} characters")
        
        return data

# ============================================================================
# BERT EMBEDDINGS WITH CACHING
# ============================================================================

class BERTEncoder:
    """BERT-based text encoder with caching for ticket embeddings"""
    
    def __init__(self, model_name: str = config.BERT_MODEL):
        print(f"Loading BERT model: {model_name}")
        config.ensure_cache_dir()
        self.model = SentenceTransformer(
            model_name,
            cache_folder=str(config.CACHE_DIR / "sentence_transformers")
        )
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        print(f"BERT model loaded. Embedding dimension: {self.embedding_dim}")
    
    def encode_texts(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        """Generate embeddings for texts with progress tracking"""
        if not texts:
            return np.array([]).reshape(0, self.embedding_dim)
        
        embeddings = self.model.encode(
            texts,
            batch_size=32,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        return embeddings

# ============================================================================
# ENHANCED VECTOR STORE
# ============================================================================

class TicketVectorStore:
    """FAISS-based vector store with enhanced similarity search"""
    
    def __init__(self, embedding_dim: int):
        self.embedding_dim = embedding_dim
        self.index = None
        self.tickets_metadata = []
        self.category_embeddings = {}
    
    def build_index(self, embeddings: np.ndarray, metadata: List[Dict]):
        """Build FAISS index with category-aware organization"""
        print(f"Building vector index with {len(embeddings)} tickets...")
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self.index.add(embeddings.astype('float32'))
        self.tickets_metadata = metadata
        self._build_category_embeddings(embeddings, metadata)
        print("Vector index built successfully!")
    
    def _build_category_embeddings(self, embeddings: np.ndarray, metadata: List[Dict]):
        """Build average embeddings for each category"""
        category_groups = {}
        for i, ticket in enumerate(metadata):
            category = ticket['category']
            if category not in category_groups:
                category_groups[category] = []
            category_groups[category].append(i)
        for category, indices in category_groups.items():
            category_embeddings = embeddings[indices]
            self.category_embeddings[category] = np.mean(category_embeddings, axis=0)
    
    def find_similar_tickets(self, query_embedding: np.ndarray, k: int = config.TOP_K_RETRIEVAL) -> Tuple[List[float], List[Dict]]:
        """Find k most similar tickets with enhanced filtering"""
        if self.index is None:
            raise ValueError("Index not built yet!")
        
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        search_k = min(k * 3, len(self.tickets_metadata))
        scores, indices = self.index.search(query_embedding.astype('float32'), search_k)
        
        results = []
        result_scores = []
        
        for score, idx in zip(scores[0], indices[0]):
            if score >= config.SIMILARITY_THRESHOLD and idx < len(self.tickets_metadata):
                results.append(self.tickets_metadata[idx])
                result_scores.append(float(score))
                
                if len(results) >= k:
                    break
        
        return result_scores, results
    
    def get_category_similarity(self, query_embedding: np.ndarray) -> Dict[str, float]:
        """Get similarity scores for each category"""
        if not self.category_embeddings:
            return {}
        
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        similarities = {}
        for category, cat_embedding in self.category_embeddings.items():
            similarity = np.dot(query_embedding[0], cat_embedding)
            similarities[category] = float(similarity)
        
        return dict(sorted(similarities.items(), key=lambda x: x[1], reverse=True))

# ============================================================================
# ENHANCED GEMINI CLASSIFIER
# ============================================================================

class GeminiTicketClassifier:
    """Enhanced Gemini AI-powered ticket classifier with better error handling"""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.model = None
        self.categories = []
        self.use_api = False
        self.rate_limit_delay = 1  # seconds between API calls
        self.last_api_call = 0
        
        if api_key and api_key.strip():
            try:
                genai.configure(api_key=api_key)
                self.model = genai.GenerativeModel(config.GEMINI_MODEL)
                self.use_api = True
                print("✅ Gemini API configured successfully")
            except Exception as e:
                print(f"❌ Gemini API setup failed: {e}")
                self.use_api = False
        else:
            print("ℹ️ No API key provided. Using similarity-based classification.")
    
    def set_categories(self, categories: List[str]):
        """Set available categories with validation"""
        self.categories = sorted(list(set(str(cat).strip() for cat in categories if cat)))
        print(f"Categories set: {len(self.categories)} categories")
    
    def classify_with_context(self, ticket_text: str, similar_tickets: List[Dict], 
                            category_similarities: Optional[Dict[str, float]] = None) -> Dict:
        """Classify ticket using multiple sources of context"""
        
        if self.use_api and self.model:
            return self._classify_with_gemini(ticket_text, similar_tickets, category_similarities)
        else:
            return self._classify_with_similarity(similar_tickets, category_similarities)
    
    def _classify_with_gemini(self, ticket_text: str, similar_tickets: List[Dict], 
                            category_similarities: Optional[Dict[str, float]] = None) -> Dict:
        """Enhanced Gemini API classification with rate limiting"""
        try:
            current_time = time.time()
            if current_time - self.last_api_call < self.rate_limit_delay:
                time.sleep(self.rate_limit_delay)
            self.last_api_call = time.time()
            
            categories_text = ", ".join(self.categories)
            context = ""
            if similar_tickets:
                context = "\n\nSimilar tickets from training data:"
                for i, ticket in enumerate(similar_tickets[:3], 1):
                    context += f"\n{i}. Category: {ticket['category']} | Text: {ticket['text'][:120]}..."

            if category_similarities:
                top_categories = list(category_similarities.keys())[:3]
                context += f"\n\nMost similar categories based on embeddings: {', '.join(top_categories)}"
            
            prompt = f"""You are an expert IT support ticket classifier. Analyze the following ticket and classify it into the most appropriate category.

Available categories: {categories_text}

Ticket to classify: "{ticket_text}"
{context}

Guidelines:
1. Consider the main issue or request in the ticket
2. Use the similar tickets as reference for classification patterns
3. Choose the category that best matches the core problem
4. Provide confidence between 0.0 and 1.0

Respond with JSON format only:
{{
    "category": "exact_category_name_from_list",
    "confidence": 0.85,
    "reasoning": "brief explanation of why this category was chosen"
}}"""

            response = self.model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.1,
                    max_output_tokens=500
                )
            )
            response_text = response.text.strip()
            try:
                json_start = response_text.find('{')
                json_end = response_text.rfind('}') + 1
                if json_start != -1 and json_end > json_start:
                    json_str = response_text[json_start:json_end]
                    result = json.loads(json_str)
                    if result.get('category') not in self.categories:
                        fallback_category = self._get_best_fallback_category(similar_tickets, category_similarities)
                        result['category'] = fallback_category
                        result['reasoning'] += " (category corrected to match available options)"
                    result['confidence'] = max(0.0, min(1.0, float(result.get('confidence', 0.5))))
                    
                    return result
                else:
                    raise ValueError("No valid JSON found in response")
                    
            except json.JSONDecodeError as e:
                print(f"JSON parsing error: {e}")
                return self._classify_with_similarity(similar_tickets, category_similarities)
                
        except Exception as e:
            print(f"Gemini classification error: {e}")
            return self._classify_with_similarity(similar_tickets, category_similarities)
    
    def _classify_with_similarity(self, similar_tickets: List[Dict], 
                                category_similarities: Optional[Dict[str, float]] = None) -> Dict:
        """Enhanced fallback classification using multiple similarity sources"""

        if similar_tickets:
            categories = [ticket['category'] for ticket in similar_tickets if ticket.get('category')]
            if categories:
                category_counter = Counter(categories)
                majority_category = category_counter.most_common(1)[0][0]
                confidence = category_counter[majority_category] / len(categories)

                if category_similarities and majority_category in category_similarities:
                    similarity_boost = category_similarities[majority_category] * 0.2
                    confidence = min(1.0, confidence + similarity_boost)
                
                return {
                    "category": majority_category,
                    "confidence": confidence,
                    "reasoning": f"Based on {len(similar_tickets)} similar tickets (majority vote)"
                }
        if category_similarities:
            best_category = max(category_similarities.items(), key=lambda x: x[1])
            return {
                "category": best_category[0],
                "confidence": min(0.7, best_category[1]),
                "reasoning": "Based on category-level embedding similarity"
            }
        
        # Last resort
        default_category = self.categories[0] if self.categories else "Unknown"
        return {
            "category": default_category,
            "confidence": 0.2,
            "reasoning": "No sufficient context available for classification"
        }
    
    def _get_best_fallback_category(self, similar_tickets: List[Dict], 
                                   category_similarities: Optional[Dict[str, float]] = None) -> str:
        """Get the best fallback category when Gemini returns invalid category"""
        if similar_tickets:
            categories = [ticket['category'] for ticket in similar_tickets if ticket.get('category')]
            if categories:
                return Counter(categories).most_common(1)[0][0]
        
        # Try highest category similarity
        if category_similarities:
            return max(category_similarities.items(), key=lambda x: x[1])[0]
        
        # Default fallback
        return self.categories[0] if self.categories else "Unknown"

# ============================================================================
# ENHANCED RAG SYSTEM
# ============================================================================

class RAGTicketClassifier:
    """Complete enhanced RAG system for ticket classification"""
    
    def __init__(self):
        self.preprocessor = TicketPreprocessor()
        self.encoder = BERTEncoder()
        self.vector_store = TicketVectorStore(self.encoder.embedding_dim)
        self.classifier = None
        self.training_data = None
        self.is_trained = False
        self.categories = []
        self.training_stats = {}
        self.classification_history = []
    
    def train_system(self, data: pd.DataFrame, api_key: str = None) -> Dict:
        """Train the RAG system with comprehensive validation and reporting"""
        try:
            print("🚀 Starting RAG system training...")
            start_time = time.time()
            
            # Initialize classifier
            self.classifier = GeminiTicketClassifier(api_key or "")
            
            # Preprocess data
            self.training_data = self.preprocessor.preprocess_dataset(data)
            
            if len(self.training_data) == 0:
                raise ValueError("No valid tickets found after preprocessing")
            
            # Extract categories and set up classifier
            self.categories = sorted(self.training_data['Topic_group'].unique().tolist())
            self.classifier.set_categories(self.categories)
            
            # Generate embeddings
            texts = self.training_data['cleaned_text'].tolist()
            print(f"🔄 Generating embeddings for {len(texts)} tickets...")
            embeddings = self.encoder.encode_texts(texts, show_progress=True)
            
            # Build metadata
            metadata = []
            for _, row in self.training_data.iterrows():
                metadata.append({
                    'ticket_id': row['ticket_id'],
                    'text': row['cleaned_text'],
                    'category': row['Topic_group'],
                    'original_text': row['Document'],
                    'keywords': row['keywords'],
                    'text_length': row['text_length']
                })

            self.vector_store.build_index(embeddings, metadata)

            category_counts = self.training_data['Topic_group'].value_counts()
            training_time = time.time() - start_time
            
            self.training_stats = {
                'total_tickets': len(self.training_data),
                'num_categories': len(self.categories),
                'categories': self.categories,
                'category_distribution': category_counts.to_dict(),
                'avg_text_length': self.training_data['text_length'].mean(),
                'training_time': training_time,
                'api_enabled': self.classifier.use_api,
                'embedding_dim': self.encoder.embedding_dim
            }
            
            self.is_trained = True
            self.classification_history = []  # Reset history
            
            print(f"✅ Training completed in {training_time:.2f} seconds!")
            
            return {
                "status": "success",
                "message": "System trained successfully!",
                "stats": self.training_stats
            }
            
        except Exception as e:
            error_message = f"Training failed: {str(e)}"
            print(f"❌ {error_message}")
            return {
                "status": "error",
                "message": error_message,
                "stats": {}
            }
    
    def classify_ticket(self, ticket_text: str) -> Dict:
        """Enhanced ticket classification with comprehensive analysis"""
        if not self.is_trained:
            return {
                "status": "error",
                "message": "System not trained yet. Please upload training data first."
            }
        
        if not ticket_text.strip():
            return {
                "status": "error", 
                "message": "Please enter a ticket description."
            }
        
        try:
            start_time = time.time()
            cleaned_ticket = self.preprocessor.clean_ticket_text(ticket_text)
            keywords = self.preprocessor.extract_keywords(cleaned_ticket)
            query_embedding = self.encoder.encode_texts([cleaned_ticket], show_progress=False)
            similarity_scores, similar_tickets = self.vector_store.find_similar_tickets(query_embedding[0])
            category_similarities = self.vector_store.get_category_similarity(query_embedding[0])
            classification_result = self.classifier.classify_with_context(
                cleaned_ticket, similar_tickets, category_similarities
            )
            
            # Record classification
            classification_time = time.time() - start_time
            classification_record = {
                "timestamp": datetime.now(),
                "original_text": ticket_text,
                "processed_text": cleaned_ticket,
                "category": classification_result['category'],
                "confidence": classification_result['confidence'],
                "processing_time": classification_time,
                "num_similar_tickets": len(similar_tickets),
                "keywords": keywords
            }
            
            self.classification_history.append(classification_record)
            
            return {
                "status": "success",
                "category": classification_result['category'],
                "confidence": classification_result['confidence'],
                "reasoning": classification_result['reasoning'],
                "similar_tickets": similar_tickets[:3],  # Top 3 for display
                "similarity_scores": similarity_scores[:3],
                "category_similarities": dict(list(category_similarities.items())[:5]),  # Top 5
                "keywords": keywords,
                "processing_time": classification_time,
                "original_text": ticket_text,
                "processed_text": cleaned_ticket
            }
            
        except Exception as e:
            return {
                "status": "error",
                "message": f"Classification error: {str(e)}"
            }
    
    def get_performance_stats(self) -> Dict:
        """Get performance statistics and insights"""
        if not self.classification_history:
            return {"message": "No classifications performed yet"}
        
        df = pd.DataFrame(self.classification_history)
        
        stats = {
            "total_classifications": len(df),
            "avg_confidence": df['confidence'].mean(),
            "avg_processing_time": df['processing_time'].mean(),
            "category_distribution": df['category'].value_counts().to_dict(),
            "confidence_by_category": df.groupby('category')['confidence'].mean().to_dict(),
            "recent_classifications": len(df[df['timestamp'] > datetime.now().replace(hour=0, minute=0, second=0)])
        }
        
        return stats

# ============================================================================
#  STREAMLIT INTERFACE
# ============================================================================

def create_enhanced_streamlit_app():
    """Create Streamlit interface with improved UI and features"""
    
    # Page configuration
    st.set_page_config(
        page_title="🎫 RAG Ticket Classifier",
        page_icon="🎫",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS
    st.markdown("""
    <style>
    .main-header {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(#DDF2FD, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        border-left: 4px solid #667eea;
        margin-bottom: 1rem;
    }
    
    .chat-message {
        padding: 1.5rem;
        border-radius: 15px;
        margin-bottom: 1rem;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
    }
    
    .user-message {
        background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%);
        border-left: 5px solid #2196f3;
    }
    
    .assistant-message {
        background: linear-gradient(135deg, #e8f5e8 0%, #c8e6c9 100%);
        border-left: 5px solid #4caf50;
    }
    
    .error-message {
        background: linear-gradient(135deg, #ffebee 0%, #ffcdd2 100%);
        border-left: 5px solid #f44336;
    }
    
    .system-message {
        background: linear-gradient(135deg, #f3e5f5 0%, #e1bee7 100%);
        border-left: 5px solid #9c27b0;
    }
    
    .confidence-high { color: #4caf50; font-weight: bold; }
    .confidence-medium { color: #ff9800; font-weight: bold; }
    .confidence-low { color: #f44336; font-weight: bold; }
    
    .example-button {
        margin: 0.2rem;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        border: 2px solid #667eea;
        background: white;
        color: #667eea;
        cursor: pointer;
        transition: all 0.3s ease;
    }
    
    .example-button:hover {
        background: #667eea;
        color: white;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🎫 Ticket Classifier</h1>
        <p>AI-Powered Support Ticket Classification </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize session state
    if 'rag_system' not in st.session_state:
        st.session_state.rag_system = RAGTicketClassifier()
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    if 'selected_example' not in st.session_state:
        st.session_state.selected_example = ""
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ System Configuration")
        
        # API Configuration
        with st.expander("🔑 API Settings", expanded=False):
            api_key = st.text_input(
                "Gemini API Key",
                type="password",
                help="Enter your Google AI Studio API key for enhanced classification",
                placeholder="Enter your API key..."
            )
            
            if api_key:
                st.success("✅ API key provided")
            else:
                st.info("ℹ️ Using similarity-based classification")
        
        st.markdown("---")
        
        # Training Section
        with st.expander("📁 Training Data", expanded=not st.session_state.rag_system.is_trained):
            st.markdown("**Upload Requirements:**")
            st.markdown("- CSV or Excel file")
            st.markdown("- 'Document' column (ticket text)")
            st.markdown("- 'Topic_group' column (categories)")
            
            uploaded_file = st.file_uploader(
                "Choose training file",
                type=['csv', 'xlsx', 'xls'],
                help="Upload your ticket training data"
            )
            
            if st.button("🚀 Train System", disabled=uploaded_file is None, use_container_width=True):
                if uploaded_file:
                    with st.spinner("Training system... This may take a few minutes"):
                        try:
                            # Read file
                            if uploaded_file.name.endswith('.csv'):
                                df = pd.read_csv(uploaded_file)
                            else:
                                df = pd.read_excel(uploaded_file)
                            
                            # Train system
                            result = st.session_state.rag_system.train_system(df, api_key)
                            
                            if result["status"] == "success":
                                st.success("🎉 Training completed successfully!")
                                
                                # Add system message to chat
                                stats = result["stats"]
                                message = f"""**System Training Completed!**
                                
📊 **Training Summary:**
- **{stats['total_tickets']}** tickets processed
- **{stats['num_categories']}** categories
- **{stats['training_time']:.1f}s** training time
- **{stats['embedding_dim']}D** embeddings
- **API Status:** {'✅ Active' if stats['api_enabled'] else '⚠️ Similarity-based'}

🎯 **System ready for classification!**"""
                                
                                st.session_state.chat_history.append({
                                    "type": "system",
                                    "message": message,
                                    "timestamp": datetime.now().strftime("%H:%M:%S")
                                })
                                
                                st.rerun()
                            else:
                                st.error(result["message"])
                        
                        except Exception as e:
                            st.error(f"Training failed: {str(e)}")
        
        st.markdown("---")
        
        # System Status
        st.subheader("📊 System Status")
        
        if st.session_state.rag_system.is_trained:
            stats = st.session_state.rag_system.training_stats
            
            # Status metrics
            col1, col2 = st.columns(2)
            with col1:
                st.metric("📋 Status", "Ready", delta="Trained")
                st.metric("🎫 Tickets", f"{stats['total_tickets']:,}")
            with col2:
                st.metric("📂 Categories", stats['num_categories'])
                api_status = "API" if stats['api_enabled'] else "Local"
                st.metric("🔧 Mode", api_status)
            
            # Performance stats
            perf_stats = st.session_state.rag_system.get_performance_stats()
            if "total_classifications" in perf_stats:
                st.markdown("### 📈 Performance")
                st.metric("Classifications", perf_stats['total_classifications'])
                st.metric("Avg Confidence", f"{perf_stats['avg_confidence']:.1%}")
                st.metric("Avg Time", f"{perf_stats['avg_processing_time']:.2f}s")
            
            # Categories breakdown
            with st.expander("📂 Categories Details"):
                for category, count in stats['category_distribution'].items():
                    percentage = (count / stats['total_tickets']) * 100
                    st.write(f"**{category}**: {count} tickets ({percentage:.1f}%)")
        else:
            st.warning("⚠️ System not trained")
            st.info("Upload training data to get started!")
        
        # Clear chat and reset
        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🧹 Clear Chat", use_container_width=True):
                st.session_state.chat_history = []
                st.rerun()
        with col2:
            if st.button("🔄 Reset System", use_container_width=True):
                st.session_state.rag_system = RAGTicketClassifier()
                st.session_state.chat_history = []
                st.success("System reset!")
                st.rerun()
    
    # Main interface
    main_col, stats_col = st.columns([2, 1])
    
    with main_col:
        st.header("💬 Chat Interface")
        
        # Chat history display
        chat_container = st.container()
        
        with chat_container:
            for chat in st.session_state.chat_history:
                timestamp = chat.get("timestamp", "")
                
                if chat["type"] == "user":
                    st.markdown(f"""
                    <div class="chat-message user-message">
                        <strong>👤 You ({timestamp}):</strong><br>
                        {chat["message"]}
                    </div>
                    """, unsafe_allow_html=True)
                
                elif chat["type"] == "assistant":
                    st.markdown(f"""
                    <div class="chat-message assistant-message">
                        <strong>🤖 Assistant ({timestamp}):</strong><br>
                        {chat["message"]}
                    </div>
                    """, unsafe_allow_html=True)
                
                elif chat["type"] == "error":
                    st.markdown(f"""
                    <div class="chat-message error-message">
                        <strong>❌ Error ({timestamp}):</strong><br>
                        {chat["message"]}
                    </div>
                    """, unsafe_allow_html=True)
                
                elif chat["type"] == "system":
                    st.markdown(f"""
                    <div class="chat-message system-message">
                        <strong>⚙️ System ({timestamp}):</strong><br>
                        {chat["message"]}
                    </div>
                    """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Example tickets section
        st.subheader("🎯Examples")
        
        examples = [
            "I can't access my email account after password reset",
            "Laptop screen is flickering and shows black lines",
            "Printer not working in accounting department",

        ]
        
        # Display examples in a grid
        example_cols = st.columns(3)
        for i, example in enumerate(examples):
            with example_cols[i % 3]:
                if st.button(
                    f"📝 {example[:30]}..." if len(example) > 30 else f"📝 {example}", 
                    key=f"example_{i}",
                    help=example,
                    use_container_width=True
                ):
                    st.session_state.selected_example = example
                    st.rerun()
        
        # Ticket input
        # Ticket input section - FIXED VERSION
        st.subheader("✍️ Enter Your Ticket")
        
        # Use session state to control the text area value
        if 'ticket_text' not in st.session_state:
            st.session_state.ticket_text = ""
        
        # Handle example selection
        if st.session_state.selected_example:
            st.session_state.ticket_text = st.session_state.selected_example
            st.session_state.selected_example = ""  # Clear the example selection
        
        user_input = st.text_area(
            "Describe your issue or request:",
            height=120,
            placeholder="Example: I'm having trouble connecting to the company VPN from my home computer. It keeps giving me authentication errors even though I'm using the correct credentials...",
            value=st.session_state.ticket_text,
            key="ticket_input_area"  # Use a different key
        )
        
        # Update session state when text changes
        if user_input != st.session_state.ticket_text:
            st.session_state.ticket_text = user_input
        
        # Classification controls
        col1, col2, col3 = st.columns([2, 1, 1])
        
        with col1:
            classify_button = st.button(
                "🎯 Classify Ticket", 
                type="primary", 
                use_container_width=True,
                disabled=not user_input.strip()
            )
        
        with col2:
            show_details = st.checkbox("Show Details", value=True)
        
        with col3:
            if st.button("🗑️ Clear Input", use_container_width=True):
                st.session_state.ticket_text = ""  # Clear session state
                st.session_state.selected_example = ""
                st.rerun()
        
        # Classification processing - FIXED VERSION
        if classify_button and user_input.strip():
            # Add user message
            st.session_state.chat_history.append({
                "type": "user",
                "message": user_input,
                "timestamp": datetime.now().strftime("%H:%M:%S")
            })
            
            # Perform classification
            with st.spinner("🔄 Analyzing ticket..."):
                result = st.session_state.rag_system.classify_ticket(user_input)
            
            if result["status"] == "success":
                # ... (keep all the existing response formatting code) ...
                # Format confidence display
                confidence = result['confidence']
                if confidence >= 0.8:
                    conf_class = "confidence-high"
                    conf_icon = "🟢"
                elif confidence >= 0.6:
                    conf_class = "confidence-medium"
                    conf_icon = "🟡"
                else:
                    conf_class = "confidence-low"
                    conf_icon = "🔴"
                
                # Build response message
                response = f"""**🎯 Classification Result:**

📋 **Category**: `{result['category']}`  
{conf_icon} **Confidence**: <span class="{conf_class}">{confidence:.1%}</span>  
⏱️ **Processing Time**: {result['processing_time']:.3f}s  
🧠 **Reasoning**: {result['reasoning']}

📝 **Your Ticket**: _{result['original_text']}_"""
                
                if show_details:
                    if result.get('keywords'):
                        response += f"\n\n🔍 **Keywords Detected**: {', '.join(result['keywords'])}"
                    
                    if result.get('category_similarities'):
                        response += "\n\n📊 **Category similarities**:"
                        for cat, sim in list(result['category_similarities'].items())[:3]:
                            response += f"\n• **{cat}**: {sim:.3f}"
                    
                    if result.get('similar_tickets'):
                        response += "\n\n🔗 **Similar Training Tickets**:"
                        for i, (ticket, score) in enumerate(
                            zip(result['similar_tickets'], result.get('similarity_scores', [])), 1
                        ):
                            response += f"\n**{i}.** *{ticket['category']}* (similarity: {score:.3f})"
                            response += f"\n   _{ticket['original_text'][:100]}..._"
                
                st.session_state.chat_history.append({
                    "type": "assistant",
                    "message": response,
                    "timestamp": datetime.now().strftime("%H:%M:%S")
                })
            else:
                st.session_state.chat_history.append({
                    "type": "error",
                    "message": result["message"],
                    "timestamp": datetime.now().strftime("%H:%M:%S")
                })
            
            # CLEAR INPUT AFTER PROCESSING - THIS WAS MISSING/INCORRECT
            st.session_state.ticket_text = ""  # Clear the text in session state
            st.rerun()  # Trigger rerun to update UI
    
    # Statistics and visualization column
    with stats_col:
        st.header("📊 Analytics")
        
        if st.session_state.rag_system.is_trained:
            stats = st.session_state.rag_system.training_stats
            
            # Training data visualization
            st.subheader("📂 Training Data")
            
            # Category distribution chart
            cat_data = pd.DataFrame([
                {"Category": cat, "Count": count} 
                for cat, count in stats['category_distribution'].items()
            ])
            
            if len(cat_data) > 0:
                fig = px.pie(
                    cat_data, 
                    values='Count', 
                    names='Category',
                    title="Category Distribution",
                    color_discrete_sequence=px.colors.qualitative.Set3
                )
                fig.update_layout(height=300, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
            
            # Performance metrics
            st.subheader("⚡ Performance")
            
            perf_stats = st.session_state.rag_system.get_performance_stats()
            if "total_classifications" in perf_stats:
                # Classification history
                st.metric("Total Classifications", perf_stats['total_classifications'])
                st.metric("Average Confidence", f"{perf_stats['avg_confidence']:.1%}")
                
                # Recent classifications by category
                if perf_stats['category_distribution']:
                    recent_cat_data = pd.DataFrame([
                        {"Category": cat, "Count": count}
                        for cat, count in perf_stats['category_distribution'].items()
                    ])
                    
                    fig = px.bar(
                        recent_cat_data,
                        x='Category',
                        y='Count',
                        title="Recent Classifications",
                        color='Count',
                        color_continuous_scale='Blues'
                    )
                    fig.update_layout(height=250, xaxis_tickangle=-45)
                    st.plotly_chart(fig, use_container_width=True)
                
                # Confidence distribution
                if len(st.session_state.rag_system.classification_history) > 0:
                    conf_data = [c['confidence'] for c in st.session_state.rag_system.classification_history]
                    fig = px.histogram(
                        x=conf_data,
                        title="Confidence Distribution",
                        nbins=10,
                        color_discrete_sequence=['#667eea']
                    )
                    fig.update_layout(height=200)
                    st.plotly_chart(fig, use_container_width=True)
            
            else:
                st.info("No classifications performed yet")
            
            # System information
            st.subheader("⚙️ System Info")
            st.markdown(f"""
            - **BERT Model**: {config.BERT_MODEL}
            - **Embedding Dim**: {stats['embedding_dim']}D
            - **Similarity Threshold**: {config.SIMILARITY_THRESHOLD}
            - **Top-K Retrieval**: {config.TOP_K_RETRIEVAL}
            - **API Mode**: {'Gemini' if stats['api_enabled'] else 'Similarity-based'}
            """)
            
        else:
            # Show getting started guide
            st.subheader("🚀 Getting Started")
            st.markdown("""
            **Steps to use the system:**
            
            1. **Upload Training Data**
            
            2. **Configure API (Optional)**

            
            3. **Train the System**

            
            4. **Start Classifying**

            """)
            

# ============================================================================
# MAIN APPLICATION
# ============================================================================

if __name__ == "__main__":
    create_enhanced_streamlit_app()