# SAP iFlow RAG Pipeline - Optimization Guide

This guide provides detailed recommendations for optimizing the SAP iFlow RAG pipeline for different use cases and scales.

## 🎯 Embedding Model Selection for SAP iFlows

### Model Recommendations by Content Type

| Content Type | Primary Model | Secondary Model | Rationale |
|--------------|---------------|-----------------|-----------|
| **Groovy Scripts** | `microsoft/codebert-base` | `microsoft/unixcoder-base` | Code-aware models understand programming constructs |
| **XML Configurations** | `sentence-transformers/all-mpnet-base-v2` | `sentence-transformers/all-MiniLM-L6-v2` | Good balance for structured text |
| **Business Descriptions** | `sentence-transformers/all-mpnet-base-v2` | `OpenAI text-embedding-ada-002` | Excellent semantic understanding |
| **Mixed Content** | `sentence-transformers/all-mpnet-base-v2` | `microsoft/codebert-base` | Balanced performance across types |
| **Properties/Config** | `sentence-transformers/all-MiniLM-L6-v2` | `sentence-transformers/all-mpnet-base-v2` | Fast processing for simple text |

### Performance vs Quality Trade-offs

```python
# High Performance (Development/Testing)
FAST_CONFIG = {
    "model": "sentence-transformers/all-MiniLM-L6-v2",
    "batch_size": 100,
    "dimensions": 384,
    "speed": "~200 texts/sec",
    "memory": "~500MB"
}

# Balanced (Production)
BALANCED_CONFIG = {
    "model": "sentence-transformers/all-mpnet-base-v2", 
    "batch_size": 50,
    "dimensions": 768,
    "speed": "~150 texts/sec",
    "memory": "~800MB"
}

# High Quality (Critical Applications)
QUALITY_CONFIG = {
    "model": "OpenAI text-embedding-ada-002",
    "batch_size": 20,
    "dimensions": 1536,
    "speed": "~50 texts/sec",
    "memory": "~100MB (API-based)"
}
```

## 🚀 Performance Optimization Strategies

### 1. Batch Size Optimization

```python
# Memory-constrained environments
batch_processor.batch_size = 25
batch_processor.db_batch_size = 50

# High-memory environments
batch_processor.batch_size = 100
batch_processor.db_batch_size = 200

# GPU-accelerated environments
batch_processor.batch_size = 200
batch_processor.db_batch_size = 500
```

### 2. Database Optimization

#### Index Strategy
```sql
-- Essential indexes for production
CREATE INDEX CONCURRENTLY idx_embedding_cosine 
ON sap_iflow_embeddings USING ivfflat (embedding vector_cosine_ops) 
WITH (lists = 100);

CREATE INDEX CONCURRENTLY idx_component_model 
ON sap_iflow_embeddings (component_type, model_name);

CREATE INDEX CONCURRENTLY idx_metadata_gin 
ON sap_iflow_embeddings USING gin (metadata);

-- For frequent similarity searches
CREATE INDEX CONCURRENTLY idx_embedding_ip 
ON sap_iflow_embeddings USING ivfflat (embedding vector_ip_ops) 
WITH (lists = 100);
```

#### Connection Pooling
```python
import psycopg2.pool

class OptimizedSupabaseManager(SupabaseManager):
    def __init__(self, min_conn=1, max_conn=10):
        super().__init__()
        self.connection_pool = psycopg2.pool.ThreadedConnectionPool(
            min_conn, max_conn,
            host=config.DB_HOST,
            port=config.DB_PORT,
            database=config.DB_NAME,
            user=config.DB_USER,
            password=config.DB_PASSWORD
        )
    
    def get_connection(self):
        return self.connection_pool.getconn()
    
    def return_connection(self, conn):
        self.connection_pool.putconn(conn)
```

### 3. Memory Management

#### Sequential Model Processing
```python
def process_models_sequentially(chunks, model_keys):
    """Process models one at a time to reduce memory usage"""
    results = {}
    
    for model_key in model_keys:
        # Initialize only current model
        embedding_generator = EmbeddingGenerator()
        embedding_generator.add_model(model_key, create_model(model_key))
        
        # Process chunks
        result = batch_processor.process_single_model(chunks, model_key)
        results[model_key] = result
        
        # Clear model from memory
        del embedding_generator
        torch.cuda.empty_cache()  # If using GPU
    
    return results
```

#### Chunk Streaming
```python
def stream_large_datasets(file_path, chunk_size=1000):
    """Stream large datasets to avoid loading everything in memory"""
    data_loader = SAP_iFlow_DataLoader()
    
    with open(file_path, 'r') as f:
        data = json.load(f)
        samples = data.get('samples', [])
        
        for i in range(0, len(samples), chunk_size):
            chunk_batch = samples[i:i + chunk_size]
            processed_chunks = data_loader.process_samples(chunk_batch)
            yield processed_chunks
```

## 🔧 SAP-Specific Optimizations

### 1. Component-Type Specific Processing

```python
class SAP_ComponentOptimizer:
    """Optimize processing based on SAP component types"""
    
    COMPONENT_CONFIGS = {
        'groovy_script': {
            'model': 'codebert',
            'batch_size': 25,  # Smaller for complex code
            'preprocessing': 'code_specific'
        },
        'xml_config': {
            'model': 'mpnet',
            'batch_size': 50,
            'preprocessing': 'xml_specific'
        },
        'properties': {
            'model': 'mini_lm',
            'batch_size': 100,  # Larger for simple text
            'preprocessing': 'minimal'
        }
    }
    
    def optimize_by_component(self, chunks):
        """Process chunks optimally based on component type"""
        grouped_chunks = self.group_by_component(chunks)
        
        for component_type, component_chunks in grouped_chunks.items():
            config = self.COMPONENT_CONFIGS.get(component_type, self.COMPONENT_CONFIGS['xml_config'])
            
            # Apply component-specific processing
            self.process_component_batch(component_chunks, config)
```

### 2. SAP System-Specific Embeddings

```python
def create_sap_system_embeddings(chunks):
    """Create specialized embeddings for different SAP systems"""
    
    system_models = {
        's4hana': 'mpnet',  # Complex business logic
        'ariba': 'mini_lm',  # Procurement-focused
        'successfactors': 'mpnet',  # HR processes
        'concur': 'mini_lm'  # Expense management
    }
    
    for chunk in chunks:
        sap_systems = chunk.metadata.get('sap_systems', [])
        
        # Choose model based on primary SAP system
        if sap_systems:
            primary_system = sap_systems[0]
            recommended_model = system_models.get(primary_system, 'mpnet')
            chunk.recommended_model = recommended_model
```

### 3. Integration Pattern Recognition

```python
class IntegrationPatternOptimizer:
    """Optimize based on SAP integration patterns"""
    
    PATTERN_KEYWORDS = {
        'point_to_point': ['direct', 'p2p', 'one-to-one'],
        'hub_and_spoke': ['hub', 'central', 'spoke'],
        'publish_subscribe': ['publish', 'subscribe', 'event'],
        'request_reply': ['request', 'reply', 'synchronous'],
        'fire_and_forget': ['async', 'fire', 'forget']
    }
    
    def detect_pattern(self, chunk_text):
        """Detect integration pattern from chunk content"""
        text_lower = chunk_text.lower()
        
        for pattern, keywords in self.PATTERN_KEYWORDS.items():
            if any(keyword in text_lower for keyword in keywords):
                return pattern
        
        return 'general'
    
    def optimize_by_pattern(self, chunks):
        """Apply pattern-specific optimizations"""
        for chunk in chunks:
            pattern = self.detect_pattern(chunk.chunk_text)
            chunk.metadata['integration_pattern'] = pattern
            
            # Pattern-specific processing
            if pattern == 'point_to_point':
                chunk.similarity_boost = 1.1  # Boost for direct integrations
            elif pattern == 'hub_and_spoke':
                chunk.similarity_boost = 1.2  # Higher boost for complex patterns
```

## 📊 Monitoring and Performance Tuning

### 1. Performance Metrics Collection

```python
class PerformanceMonitor:
    """Monitor and collect performance metrics"""
    
    def __init__(self):
        self.metrics = {
            'embedding_generation': [],
            'database_operations': [],
            'query_performance': [],
            'memory_usage': []
        }
    
    def track_embedding_generation(self, model_key, batch_size, processing_time):
        self.metrics['embedding_generation'].append({
            'model': model_key,
            'batch_size': batch_size,
            'processing_time': processing_time,
            'texts_per_second': batch_size / processing_time,
            'timestamp': time.time()
        })
    
    def get_performance_summary(self):
        """Generate performance summary"""
        summary = {}
        
        for metric_type, data in self.metrics.items():
            if data:
                summary[metric_type] = {
                    'count': len(data),
                    'avg_time': np.mean([d.get('processing_time', 0) for d in data]),
                    'total_time': sum(d.get('processing_time', 0) for d in data)
                }
        
        return summary
```

### 2. Adaptive Batch Sizing

```python
class AdaptiveBatchProcessor(BatchProcessor):
    """Automatically adjust batch sizes based on performance"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.performance_history = []
        self.target_memory_mb = 2000  # Target memory usage
    
    def adaptive_batch_size(self, model_key):
        """Calculate optimal batch size based on model and memory"""
        model = self.embedding_generator.models[model_key]
        
        # Base batch size on model dimensions and available memory
        if model.dimensions <= 384:
            base_batch = 100
        elif model.dimensions <= 768:
            base_batch = 50
        else:
            base_batch = 25
        
        # Adjust based on recent performance
        if self.performance_history:
            recent_memory = np.mean([p['memory_used'] for p in self.performance_history[-5:]])
            if recent_memory > self.target_memory_mb:
                base_batch = max(10, int(base_batch * 0.8))
        
        return base_batch
```

### 3. Query Optimization

```python
class QueryOptimizer:
    """Optimize query performance"""
    
    def __init__(self, rag_interface):
        self.rag = rag_interface
        self.query_cache = {}
        self.performance_stats = {}
    
    def optimized_query(self, query_text, **kwargs):
        """Optimized query with caching and performance tracking"""
        
        # Check cache first
        cache_key = f"{query_text}_{kwargs.get('model_key', 'default')}"
        if cache_key in self.query_cache:
            return self.query_cache[cache_key]
        
        # Optimize parameters based on query type
        optimized_kwargs = self.optimize_query_params(query_text, **kwargs)
        
        # Execute query
        start_time = time.time()
        result = self.rag.query(query_text, **optimized_kwargs)
        processing_time = time.time() - start_time
        
        # Cache result if it's good
        if result.total_results > 0:
            self.query_cache[cache_key] = result
        
        # Track performance
        self.track_query_performance(query_text, processing_time, result.total_results)
        
        return result
    
    def optimize_query_params(self, query_text, **kwargs):
        """Optimize query parameters based on content"""
        optimized = kwargs.copy()
        
        # Adjust similarity threshold based on query complexity
        query_words = len(query_text.split())
        if query_words < 5:
            optimized['similarity_threshold'] = 0.8  # Higher threshold for short queries
        elif query_words > 15:
            optimized['similarity_threshold'] = 0.6  # Lower threshold for complex queries
        
        # Adjust top_k based on query type
        if any(word in query_text.lower() for word in ['example', 'examples', 'similar']):
            optimized['top_k'] = min(10, optimized.get('top_k', 5) * 2)
        
        return optimized
```

## 🎯 Production Deployment Recommendations

### 1. Infrastructure Setup

```yaml
# docker-compose.yml for production deployment
version: '3.8'
services:
  rag-api:
    build: .
    environment:
      - ENVIRONMENT=production
      - LOG_LEVEL=INFO
      - BATCH_SIZE=50
      - DB_POOL_SIZE=20
    resources:
      limits:
        memory: 4G
        cpus: '2.0'
    
  redis-cache:
    image: redis:alpine
    command: redis-server --maxmemory 1gb --maxmemory-policy allkeys-lru
    
  monitoring:
    image: prom/prometheus
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml
```

### 2. Scaling Strategies

#### Horizontal Scaling
```python
# Use multiple workers for different models
WORKER_CONFIG = {
    'mini_lm_worker': {
        'models': ['mini_lm'],
        'batch_size': 100,
        'memory_limit': '2GB'
    },
    'mpnet_worker': {
        'models': ['mpnet'],
        'batch_size': 50,
        'memory_limit': '4GB'
    },
    'codebert_worker': {
        'models': ['codebert'],
        'batch_size': 25,
        'memory_limit': '6GB'
    }
}
```

#### Load Balancing
```python
class LoadBalancedRAG:
    """Distribute queries across multiple RAG instances"""
    
    def __init__(self, rag_instances):
        self.instances = rag_instances
        self.current_instance = 0
    
    def query(self, query_text, **kwargs):
        """Route query to least loaded instance"""
        instance = self.get_best_instance()
        return instance.query(query_text, **kwargs)
    
    def get_best_instance(self):
        """Simple round-robin load balancing"""
        instance = self.instances[self.current_instance]
        self.current_instance = (self.current_instance + 1) % len(self.instances)
        return instance
```

### 3. Monitoring and Alerting

```python
# Performance monitoring
PERFORMANCE_THRESHOLDS = {
    'query_response_time': 2.0,  # seconds
    'embedding_generation_rate': 50,  # texts/second
    'memory_usage': 0.8,  # 80% of available memory
    'error_rate': 0.05  # 5% error rate
}

def setup_monitoring():
    """Setup performance monitoring and alerting"""
    import prometheus_client
    
    # Define metrics
    query_duration = prometheus_client.Histogram('rag_query_duration_seconds')
    embedding_rate = prometheus_client.Gauge('rag_embedding_rate_texts_per_second')
    memory_usage = prometheus_client.Gauge('rag_memory_usage_bytes')
    error_count = prometheus_client.Counter('rag_errors_total')
    
    return {
        'query_duration': query_duration,
        'embedding_rate': embedding_rate,
        'memory_usage': memory_usage,
        'error_count': error_count
    }
```

## 🔍 Troubleshooting Performance Issues

### Common Performance Problems and Solutions

1. **Slow Embedding Generation**
   - Reduce batch size
   - Use lighter models (MiniLM instead of MPNet)
   - Enable GPU acceleration if available

2. **High Memory Usage**
   - Process models sequentially
   - Implement streaming for large datasets
   - Use connection pooling

3. **Slow Vector Search**
   - Ensure pgvector indexes are created
   - Increase `lists` parameter in index creation
   - Use component type filtering

4. **Poor Query Performance**
   - Implement query result caching
   - Optimize similarity thresholds
   - Use adaptive batch sizing

### Performance Debugging Tools

```python
def debug_performance(rag_interface, test_queries):
    """Debug performance issues with detailed profiling"""
    import cProfile
    import pstats
    
    profiler = cProfile.Profile()
    
    for query in test_queries:
        profiler.enable()
        result = rag_interface.query(query)
        profiler.disable()
        
        # Analyze performance
        stats = pstats.Stats(profiler)
        stats.sort_stats('cumulative')
        stats.print_stats(10)  # Top 10 functions
```

This optimization guide provides comprehensive strategies for maximizing the performance of your SAP iFlow RAG pipeline across different scales and use cases.
