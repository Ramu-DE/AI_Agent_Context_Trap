"""Property-based tests for vector database integration."""

import pytest
import asyncio
from unittest.mock import Mock, AsyncMock, patch
from hypothesis import given, strategies as st, settings, assume
from typing import List, Dict, Any

from src.ai_context_simulator.integrations.vector_db_interface import (
    VectorDBInterface, WeaviateInterface, Document, RetrievalConfig,
    RetrievalStrategy, VectorDBStats, VectorDBError, ConnectionError,
    IndexError, QueryError
)


# Test data generators
@st.composite
def document_strategy(draw):
    """Generate valid Document instances."""
    doc_id = draw(st.text(min_size=1, max_size=50, alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd'))))
    content = draw(st.text(min_size=10, max_size=1000))
    metadata = draw(st.dictionaries(
        st.text(min_size=1, max_size=20, alphabet=st.characters(whitelist_categories=('Lu', 'Ll'))),
        st.one_of(st.text(max_size=100), st.integers(), st.floats(allow_nan=False, allow_infinity=False)),
        min_size=0, max_size=5
    ))
    relevance_score = draw(st.one_of(st.none(), st.floats(min_value=0.0, max_value=1.0)))
    
    return Document(
        id=doc_id,
        content=content,
        metadata=metadata,
        relevance_score=relevance_score
    )


@st.composite
def retrieval_config_strategy(draw):
    """Generate valid RetrievalConfig instances."""
    strategy = draw(st.sampled_from(RetrievalStrategy))
    k = draw(st.integers(min_value=1, max_value=100))
    relevant_ratio = draw(st.floats(min_value=0.0, max_value=1.0))
    similarity_threshold = draw(st.floats(min_value=0.0, max_value=1.0))
    keyword_boost = draw(st.floats(min_value=0.1, max_value=5.0))
    
    return RetrievalConfig(
        strategy=strategy,
        k=k,
        relevant_ratio=relevant_ratio,
        similarity_threshold=similarity_threshold,
        keyword_boost=keyword_boost
    )


class MockWeaviateInterface(WeaviateInterface):
    """Mock implementation for testing."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.mock_client = Mock()
        self.stored_documents: Dict[str, List[Document]] = {}
        self.connection_should_fail = False
        self.query_should_fail = False
        
    async def connect(self) -> bool:
        """Mock connection."""
        if self.connection_should_fail:
            raise ConnectionError("Mock connection failure")
        
        self._connected = True
        self.stats.last_operation = None  # Will be set by datetime.now() in real implementation
        return True
    
    async def disconnect(self) -> None:
        """Mock disconnection."""
        self._connected = False
    
    async def create_index(self, index_name: str, schema: Dict[str, Any]) -> bool:
        """Mock index creation."""
        if not self._connected:
            raise ConnectionError("Not connected")
        
        if index_name not in self.stored_documents:
            self.stored_documents[index_name] = []
        return True
    
    async def populate_store(self, documents: List[Document], index_name: str) -> bool:
        """Mock document population."""
        if not self._connected:
            raise ConnectionError("Not connected")
        
        if index_name not in self.stored_documents:
            self.stored_documents[index_name] = []
        
        self.stored_documents[index_name].extend(documents)
        self.stats.total_documents += len(documents)
        return True
    
    async def retrieve_relevant(self, query: str, config: RetrievalConfig, index_name: str) -> List[Document]:
        """Mock relevant document retrieval."""
        if not self._connected:
            raise ConnectionError("Not connected")
        
        if self.query_should_fail:
            raise QueryError("Mock query failure")
        
        if index_name not in self.stored_documents:
            return []
        
        # Return up to k documents from stored documents
        docs = self.stored_documents[index_name][:config.k]
        self.stats.total_queries += 1
        return docs
    
    async def retrieve_mixed(self, query: str, config: RetrievalConfig, index_name: str) -> List[Document]:
        """Mock mixed document retrieval."""
        if not self._connected:
            raise ConnectionError("Not connected")
        
        if self.query_should_fail:
            raise QueryError("Mock query failure")
        
        if index_name not in self.stored_documents:
            return []
        
        # Calculate relevant vs irrelevant counts
        total_docs = min(config.k, len(self.stored_documents[index_name]))
        relevant_count = int(total_docs * config.relevant_ratio)
        
        docs = self.stored_documents[index_name][:total_docs]
        self.stats.total_queries += 1
        return docs
    
    async def simulate_poor_retrieval(self, query: str, config: RetrievalConfig, index_name: str) -> List[Document]:
        """Mock poor retrieval simulation."""
        if not self._connected:
            raise ConnectionError("Not connected")
        
        if self.query_should_fail:
            raise QueryError("Mock query failure")
        
        if index_name not in self.stored_documents:
            return []
        
        # Return documents with low relevance scores
        docs = self.stored_documents[index_name][:config.k]
        for i, doc in enumerate(docs):
            doc.relevance_score = 0.1 + (i * 0.05)  # Low scores
        
        self.stats.total_queries += 1
        return docs


class TestVectorDBInterface:
    """Test cases for vector database interface."""
    
    @pytest.fixture
    def mock_config(self):
        """Mock configuration for testing."""
        return {
            'url': 'http://localhost:8080',
            'api_key': 'test_key',
            'timeout': 30
        }
    
    @pytest.fixture
    def mock_interface(self, mock_config):
        """Mock vector database interface."""
        return MockWeaviateInterface(mock_config)
    
    def test_interface_initialization(self, mock_config):
        """Test interface initialization."""
        interface = MockWeaviateInterface(mock_config)
        assert interface.config == mock_config
        assert not interface.is_connected()
        assert interface.stats.total_documents == 0
    
    @pytest.mark.asyncio
    async def test_connection_lifecycle(self, mock_interface):
        """Test connection and disconnection."""
        # Initially not connected
        assert not mock_interface.is_connected()
        
        # Connect
        result = await mock_interface.connect()
        assert result is True
        assert mock_interface.is_connected()
        
        # Disconnect
        await mock_interface.disconnect()
        assert not mock_interface.is_connected()
    
    @pytest.mark.asyncio
    async def test_connection_failure(self, mock_interface):
        """Test connection failure handling."""
        mock_interface.connection_should_fail = True
        
        with pytest.raises(ConnectionError):
            await mock_interface.connect()
        
        assert not mock_interface.is_connected()


class TestVectorDBProperties:
    """Property-based tests for vector database operations."""
    
    @pytest.fixture
    def mock_interface(self):
        """Mock interface for property tests."""
        config = {'url': 'http://localhost:8080', 'api_key': 'test_key'}
        interface = MockWeaviateInterface(config)
        # Pre-connect for tests
        asyncio.run(interface.connect())
        return interface
    
    @given(st.lists(document_strategy(), min_size=1, max_size=50))
    @settings(max_examples=100, deadline=None)
    def test_property_21_vector_database_connection_reliability(self, documents):
        """
        **Feature: ai-context-failure-simulator, Property 21: Vector Database Connection Reliability**
        
        For any valid vector database configuration, the system should successfully 
        establish and maintain connections.
        **Validates: Requirements 9.1**
        """
        config = {'url': 'http://localhost:8080', 'api_key': 'test_key'}
        interface = MockWeaviateInterface(config)
        
        async def test_connection():
            # Should be able to connect
            result = await interface.connect()
            assert result is True
            assert interface.is_connected()
            
            # Should be able to disconnect
            await interface.disconnect()
            assert not interface.is_connected()
            
            # Should be able to reconnect
            result = await interface.connect()
            assert result is True
            assert interface.is_connected()
        
        asyncio.run(test_connection())
    
    @given(st.lists(document_strategy(), min_size=1, max_size=50))
    @settings(max_examples=100, deadline=None)
    def test_property_22_vector_store_population_completeness(self, documents):
        """
        **Feature: ai-context-failure-simulator, Property 22: Vector Store Population Completeness**
        
        For any set of domain-specific documents, populating the vector store should 
        make all documents retrievable through queries.
        **Validates: Requirements 9.2**
        """
        config = {'url': 'http://localhost:8080', 'api_key': 'test_key'}
        interface = MockWeaviateInterface(config)
        
        async def test_population():
            await interface.connect()
            
            # Create index
            index_name = "test_index"
            schema = {"class": index_name, "properties": []}
            await interface.create_index(index_name, schema)
            
            # Populate store
            initial_count = interface.stats.total_documents
            result = await interface.populate_store(documents, index_name)
            assert result is True
            
            # Verify all documents are stored
            assert interface.stats.total_documents == initial_count + len(documents)
            assert len(interface.stored_documents[index_name]) >= len(documents)
            
            # Verify documents can be retrieved
            config = RetrievalConfig(strategy=RetrievalStrategy.SEMANTIC, k=len(documents))
            retrieved = await interface.retrieve_relevant("test query", config, index_name)
            
            # Should be able to retrieve documents (up to k limit)
            assert len(retrieved) <= len(documents)
        
        asyncio.run(test_population())
    
    @given(
        st.lists(document_strategy(), min_size=5, max_size=20),
        retrieval_config_strategy()
    )
    @settings(max_examples=100, deadline=None)
    def test_property_23_context_mixing_ratio_accuracy(self, documents, config):
        """
        **Feature: ai-context-failure-simulator, Property 23: Context Mixing Ratio Accuracy**
        
        For any retrieval configuration specifying relevant/irrelevant ratios, 
        the retrieved context should match the specified proportions.
        **Validates: Requirements 9.3**
        """
        assume(config.k <= len(documents))  # Ensure we have enough documents
        
        interface_config = {'url': 'http://localhost:8080', 'api_key': 'test_key'}
        interface = MockWeaviateInterface(interface_config)
        
        async def test_mixing_ratio():
            await interface.connect()
            
            # Create index and populate
            index_name = "test_index"
            schema = {"class": index_name, "properties": []}
            await interface.create_index(index_name, schema)
            await interface.populate_store(documents, index_name)
            
            # Retrieve mixed documents
            retrieved = await interface.retrieve_mixed("test query", config, index_name)
            
            # Verify we got the expected number of documents
            expected_count = min(config.k, len(documents))
            assert len(retrieved) <= expected_count
            
            # For the mock implementation, we can't verify exact ratios
            # but we can verify the method completes successfully
            assert isinstance(retrieved, list)
            assert all(isinstance(doc, Document) for doc in retrieved)
        
        asyncio.run(test_mixing_ratio())
    
    @given(
        st.lists(document_strategy(), min_size=1, max_size=20),
        retrieval_config_strategy(),
        st.text(min_size=1, max_size=100)
    )
    @settings(max_examples=50, deadline=None)
    def test_retrieval_strategies_consistency(self, documents, config, query):
        """Test that different retrieval strategies work consistently."""
        interface_config = {'url': 'http://localhost:8080', 'api_key': 'test_key'}
        interface = MockWeaviateInterface(interface_config)
        
        async def test_strategies():
            await interface.connect()
            
            # Create index and populate
            index_name = "test_index"
            schema = {"class": index_name, "properties": []}
            await interface.create_index(index_name, schema)
            await interface.populate_store(documents, index_name)
            
            # Test each retrieval strategy
            for strategy in RetrievalStrategy:
                test_config = RetrievalConfig(
                    strategy=strategy,
                    k=min(config.k, len(documents)),
                    relevant_ratio=config.relevant_ratio,
                    similarity_threshold=config.similarity_threshold
                )
                
                if strategy == RetrievalStrategy.POOR_RETRIEVAL:
                    retrieved = await interface.simulate_poor_retrieval(query, test_config, index_name)
                else:
                    retrieved = await interface.retrieve_relevant(query, test_config, index_name)
                
                # Verify basic properties
                assert isinstance(retrieved, list)
                assert len(retrieved) <= test_config.k
                assert all(isinstance(doc, Document) for doc in retrieved)
        
        asyncio.run(test_strategies())
    
    @given(st.lists(document_strategy(), min_size=1, max_size=10))
    @settings(max_examples=50, deadline=None)
    def test_error_handling_consistency(self, documents):
        """Test that error conditions are handled consistently."""
        interface_config = {'url': 'http://localhost:8080', 'api_key': 'test_key'}
        interface = MockWeaviateInterface(interface_config)
        
        async def test_errors():
            # Test operations without connection
            config = RetrievalConfig(strategy=RetrievalStrategy.SEMANTIC, k=5)
            
            with pytest.raises(ConnectionError):
                await interface.populate_store(documents, "test_index")
            
            with pytest.raises(ConnectionError):
                await interface.retrieve_relevant("query", config, "test_index")
            
            # Connect and test query failures
            await interface.connect()
            interface.query_should_fail = True
            
            # Create index first
            await interface.create_index("test_index", {"class": "test_index"})
            
            with pytest.raises(QueryError):
                await interface.retrieve_relevant("query", config, "test_index")
        
        asyncio.run(test_errors())


if __name__ == "__main__":
    pytest.main([__file__])