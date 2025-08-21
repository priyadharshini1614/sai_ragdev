"""
Supabase database connection and schema management for SAP iFlow RAG pipeline
"""
import logging
import json
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import psycopg2
from psycopg2.extras import RealDictCursor
from supabase import create_client, Client
from config import config

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SupabaseManager:
    """Manages Supabase connection and database operations"""
    
    def __init__(self):
        self.supabase_client: Optional[Client] = None
        self.pg_connection = None
        self.table_name = "sap_iflow_embeddings"
        
    def connect(self):
        """Establish connections to Supabase"""
        try:
            # Supabase client for general operations
            self.supabase_client = create_client(
                config.SUPABASE_URL,
                config.SUPABASE_SERVICE_KEY
            )
            logger.info("Supabase client connected successfully")
            
            # Direct PostgreSQL connection for vector operations
            self.pg_connection = psycopg2.connect(
                host=config.DB_HOST,
                port=config.DB_PORT,
                database=config.DB_NAME,
                user=config.DB_USER,
                password=config.DB_PASSWORD
            )
            logger.info("PostgreSQL connection established successfully")
            
        except Exception as e:
            logger.error(f"Error connecting to Supabase: {e}")
            raise
    
    def disconnect(self):
        """Close database connections"""
        if self.pg_connection:
            self.pg_connection.close()
            logger.info("PostgreSQL connection closed")
    
    def enable_pgvector(self):
        """Enable pgvector extension in the database"""
        try:
            with self.pg_connection.cursor() as cursor:
                cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                self.pg_connection.commit()
                logger.info("pgvector extension enabled")
        except Exception as e:
            logger.error(f"Error enabling pgvector: {e}")
            raise
    
    def create_embeddings_table(self, dimensions: int = 1536):
        """Create the embeddings table with vector support"""
        try:
            create_table_sql = f"""
            CREATE TABLE IF NOT EXISTS {self.table_name} (
                id SERIAL PRIMARY KEY,
                chunk_id VARCHAR(255) UNIQUE NOT NULL,
                chunk_text TEXT NOT NULL,
                instruction TEXT,
                input_text TEXT,
                output TEXT,
                component_type VARCHAR(100),
                file_source VARCHAR(255),
                metadata JSONB,
                embedding VECTOR({dimensions}),
                model_name VARCHAR(255),
                created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
                updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
            );
            """
            
            with self.pg_connection.cursor() as cursor:
                cursor.execute(create_table_sql)
                self.pg_connection.commit()
                logger.info(f"Table {self.table_name} created successfully with {dimensions} dimensions")
                
            # Create indexes for better performance
            self.create_indexes()
            
        except Exception as e:
            logger.error(f"Error creating embeddings table: {e}")
            raise
    
    def create_indexes(self):
        """Create indexes for better query performance"""
        try:
            indexes = [
                f"CREATE INDEX IF NOT EXISTS idx_{self.table_name}_chunk_id ON {self.table_name} (chunk_id);",
                f"CREATE INDEX IF NOT EXISTS idx_{self.table_name}_component_type ON {self.table_name} (component_type);",
                f"CREATE INDEX IF NOT EXISTS idx_{self.table_name}_model_name ON {self.table_name} (model_name);",
                f"CREATE INDEX IF NOT EXISTS idx_{self.table_name}_embedding_cosine ON {self.table_name} USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);",
                f"CREATE INDEX IF NOT EXISTS idx_{self.table_name}_metadata_gin ON {self.table_name} USING gin (metadata);"
            ]
            
            with self.pg_connection.cursor() as cursor:
                for index_sql in indexes:
                    cursor.execute(index_sql)
                self.pg_connection.commit()
                logger.info("Indexes created successfully")
                
        except Exception as e:
            logger.error(f"Error creating indexes: {e}")
            # Don't raise here as indexes are optional for basic functionality
    
    def insert_embeddings_batch(self, chunks_data: List[Dict[str, Any]], batch_size: int = 100) -> int:
        """Insert embeddings in batches for better performance"""
        try:
            total_inserted = 0
            
            for i in range(0, len(chunks_data), batch_size):
                batch = chunks_data[i:i + batch_size]
                
                insert_sql = f"""
                INSERT INTO {self.table_name} 
                (chunk_id, chunk_text, instruction, input_text, output, component_type, 
                 file_source, metadata, embedding, model_name)
                VALUES %s
                ON CONFLICT (chunk_id) DO UPDATE SET
                    chunk_text = EXCLUDED.chunk_text,
                    instruction = EXCLUDED.instruction,
                    input_text = EXCLUDED.input_text,
                    output = EXCLUDED.output,
                    component_type = EXCLUDED.component_type,
                    file_source = EXCLUDED.file_source,
                    metadata = EXCLUDED.metadata,
                    embedding = EXCLUDED.embedding,
                    model_name = EXCLUDED.model_name,
                    updated_at = NOW()
                """
                
                # Prepare batch data
                batch_values = []
                for chunk_data in batch:
                    embedding_list = chunk_data['embedding'].tolist() if isinstance(chunk_data['embedding'], np.ndarray) else chunk_data['embedding']
                    
                    values = (
                        chunk_data['chunk_id'],
                        chunk_data['chunk_text'],
                        chunk_data.get('instruction', ''),
                        chunk_data.get('input_text', ''),
                        chunk_data.get('output', ''),
                        chunk_data.get('component_type', ''),
                        chunk_data.get('file_source', ''),
                        json.dumps(chunk_data.get('metadata', {})),
                        embedding_list,
                        chunk_data.get('model_name', '')
                    )
                    batch_values.append(values)
                
                # Execute batch insert
                with self.pg_connection.cursor() as cursor:
                    from psycopg2.extras import execute_values
                    execute_values(cursor, insert_sql, batch_values)
                    self.pg_connection.commit()
                    
                total_inserted += len(batch)
                logger.info(f"Inserted batch {i//batch_size + 1}: {len(batch)} records (Total: {total_inserted})")
            
            logger.info(f"Successfully inserted {total_inserted} embeddings")
            return total_inserted
            
        except Exception as e:
            logger.error(f"Error inserting embeddings batch: {e}")
            if self.pg_connection:
                self.pg_connection.rollback()
            raise
    
    def search_similar_embeddings(self, query_embedding: np.ndarray, limit: int = 5, 
                                 similarity_threshold: float = 0.7, 
                                 component_type: Optional[str] = None,
                                 model_name: Optional[str] = None) -> List[Dict[str, Any]]:
        """Search for similar embeddings using cosine similarity"""
        try:
            # Convert numpy array to list
            query_vector = query_embedding.tolist() if isinstance(query_embedding, np.ndarray) else query_embedding
            
            # Build WHERE clause
            where_conditions = ["1 - (embedding <=> %s::vector) >= %s"]
            params = [query_vector, similarity_threshold]
            
            if component_type:
                where_conditions.append("component_type = %s")
                params.append(component_type)
                
            if model_name:
                where_conditions.append("model_name = %s")
                params.append(model_name)
            
            where_clause = " AND ".join(where_conditions)
            
            search_sql = f"""
            SELECT 
                chunk_id,
                chunk_text,
                instruction,
                input_text,
                output,
                component_type,
                file_source,
                metadata,
                model_name,
                1 - (embedding <=> %s::vector) AS similarity_score,
                created_at
            FROM {self.table_name}
            WHERE {where_clause}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """
            
            # Add query vector and limit to params
            final_params = [query_vector] + params + [query_vector, limit]
            
            with self.pg_connection.cursor(cursor_factory=RealDictCursor) as cursor:
                cursor.execute(search_sql, final_params)
                results = cursor.fetchall()
                
            # Convert to list of dictionaries
            search_results = []
            for row in results:
                result = dict(row)
                # Parse metadata JSON
                if result['metadata']:
                    result['metadata'] = json.loads(result['metadata']) if isinstance(result['metadata'], str) else result['metadata']
                search_results.append(result)
            
            logger.info(f"Found {len(search_results)} similar embeddings")
            return search_results
            
        except Exception as e:
            logger.error(f"Error searching similar embeddings: {e}")
            raise
    
    def get_table_stats(self) -> Dict[str, Any]:
        """Get statistics about the embeddings table"""
        try:
            stats_sql = f"""
            SELECT 
                COUNT(*) as total_records,
                COUNT(DISTINCT component_type) as unique_component_types,
                COUNT(DISTINCT model_name) as unique_models,
                AVG(LENGTH(chunk_text)) as avg_chunk_length,
                MIN(created_at) as earliest_record,
                MAX(created_at) as latest_record
            FROM {self.table_name}
            """
            
            with self.pg_connection.cursor(cursor_factory=RealDictCursor) as cursor:
                cursor.execute(stats_sql)
                stats = dict(cursor.fetchone())
                
            # Get component type distribution
            component_sql = f"""
            SELECT component_type, COUNT(*) as count
            FROM {self.table_name}
            GROUP BY component_type
            ORDER BY count DESC
            """
            
            with self.pg_connection.cursor(cursor_factory=RealDictCursor) as cursor:
                cursor.execute(component_sql)
                component_distribution = [dict(row) for row in cursor.fetchall()]
            
            stats['component_distribution'] = component_distribution
            
            return stats
            
        except Exception as e:
            logger.error(f"Error getting table stats: {e}")
            return {"error": str(e)}
    
    def delete_embeddings_by_model(self, model_name: str) -> int:
        """Delete embeddings for a specific model"""
        try:
            delete_sql = f"DELETE FROM {self.table_name} WHERE model_name = %s"
            
            with self.pg_connection.cursor() as cursor:
                cursor.execute(delete_sql, (model_name,))
                deleted_count = cursor.rowcount
                self.pg_connection.commit()
                
            logger.info(f"Deleted {deleted_count} embeddings for model {model_name}")
            return deleted_count
            
        except Exception as e:
            logger.error(f"Error deleting embeddings for model {model_name}: {e}")
            raise
    
    def table_exists(self) -> bool:
        """Check if the embeddings table exists"""
        try:
            check_sql = """
            SELECT EXISTS (
                SELECT FROM information_schema.tables 
                WHERE table_name = %s
            )
            """
            
            with self.pg_connection.cursor() as cursor:
                cursor.execute(check_sql, (self.table_name,))
                exists = cursor.fetchone()[0]
                
            return exists
            
        except Exception as e:
            logger.error(f"Error checking if table exists: {e}")
            return False
