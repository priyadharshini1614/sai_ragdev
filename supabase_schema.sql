
-- Create table for SAP iFlow chunks
CREATE TABLE IF NOT EXISTS sap_iflow_chunks (
    id SERIAL PRIMARY KEY,
    chunk_id VARCHAR(255) UNIQUE NOT NULL,
    chunk_text TEXT NOT NULL,
    instruction TEXT,
    input_text TEXT,
    output TEXT,
    component_type VARCHAR(100),
    file_source VARCHAR(255),
    sap_systems TEXT,
    technologies TEXT,
    complexity_score INTEGER DEFAULT 1,
    chunk_length INTEGER,
    has_code BOOLEAN DEFAULT FALSE,
    has_xml BOOLEAN DEFAULT FALSE,
    has_properties BOOLEAN DEFAULT FALSE,
    is_configuration BOOLEAN DEFAULT FALSE,
    is_integration BOOLEAN DEFAULT FALSE,
    has_error_handling BOOLEAN DEFAULT FALSE,
    metadata_json JSONB,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Create indexes for better performance
CREATE INDEX IF NOT EXISTS idx_sap_iflow_chunk_id ON sap_iflow_chunks (chunk_id);
CREATE INDEX IF NOT EXISTS idx_sap_iflow_component_type ON sap_iflow_chunks (component_type);
CREATE INDEX IF NOT EXISTS idx_sap_iflow_sap_systems ON sap_iflow_chunks (sap_systems);
CREATE INDEX IF NOT EXISTS idx_sap_iflow_technologies ON sap_iflow_chunks (technologies);
CREATE INDEX IF NOT EXISTS idx_sap_iflow_complexity ON sap_iflow_chunks (complexity_score);
CREATE INDEX IF NOT EXISTS idx_sap_iflow_metadata_gin ON sap_iflow_chunks USING gin (metadata_json);
CREATE INDEX IF NOT EXISTS idx_sap_iflow_text_search ON sap_iflow_chunks USING gin (to_tsvector('english', chunk_text));

-- Create full-text search function
CREATE OR REPLACE FUNCTION search_sap_iflow_chunks(search_query TEXT, limit_count INTEGER DEFAULT 10)
RETURNS TABLE (
    chunk_id VARCHAR,
    chunk_text TEXT,
    component_type VARCHAR,
    sap_systems TEXT,
    technologies TEXT,
    rank REAL
) AS $$
BEGIN
    RETURN QUERY
    SELECT 
        c.chunk_id,
        c.chunk_text,
        c.component_type,
        c.sap_systems,
        c.technologies,
        ts_rank(to_tsvector('english', c.chunk_text), plainto_tsquery('english', search_query)) as rank
    FROM sap_iflow_chunks c
    WHERE to_tsvector('english', c.chunk_text) @@ plainto_tsquery('english', search_query)
    ORDER BY rank DESC
    LIMIT limit_count;
END;
$$ LANGUAGE plpgsql;
