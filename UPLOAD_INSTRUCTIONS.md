# SAP iFlow Chunks - Supabase Upload Instructions

## SUCCESS! Your TSV File is Ready

### Files Created:
1. **sap_iflow_chunks.tsv** - Your data in TSV format (426 chunks)
2. **supabase_schema.sql** - Database schema to create in Supabase

### Data Summary:
- **Total chunks**: 426
- **Component types**: groovy_script (297), xml_config (57), properties (48), bpmn (24)
- **SAP Systems**: S4HANA (408), SAP_Cloud (90), SAP_CPI (66)
- **Technologies**: HTTP (141), XML (102), GROOVY (75), BPMN (57), SOAP (48)
- **Chunks with code**: 297
- **Chunks with XML**: 102
- **Chunks with error handling**: 84

## Upload Steps:

### Option 1: Using Supabase Dashboard (Recommended)
1. Go to your Supabase project dashboard
2. Navigate to **"SQL Editor"**
3. Run the contents of `supabase_schema.sql` to create the table
4. Go to **"Table Editor"**
5. Find the `sap_iflow_chunks` table
6. Click **"Insert"** -> **"Import data from CSV"**
7. Upload `sap_iflow_chunks.tsv`
8. Set delimiter to **"Tab"**
9. Map columns correctly and import

### Option 2: Using psql Command Line
```bash
# Connect to your Supabase database
psql "postgresql://postgres:[YOUR-PASSWORD]@db.dbtkffmwrjqmmevlhddk.supabase.co:5432/postgres"

# Create the schema
\i supabase_schema.sql

# Import the TSV file
\copy sap_iflow_chunks(chunk_id, chunk_text, instruction, input_text, output, component_type, file_source, sap_systems, technologies, complexity_score, chunk_length, has_code, has_xml, has_properties, is_configuration, is_integration, has_error_handling, metadata_json) FROM 'sap_iflow_chunks.tsv' WITH (FORMAT csv, HEADER true, DELIMITER E'\t');
```

## After Upload - Test Your Data:

### Check Upload Success
```sql
-- Check total records
SELECT COUNT(*) FROM sap_iflow_chunks;

-- Check component type distribution
SELECT component_type, COUNT(*)
FROM sap_iflow_chunks
GROUP BY component_type
ORDER BY COUNT(*) DESC;

-- Check SAP systems
SELECT sap_systems, COUNT(*)
FROM sap_iflow_chunks
WHERE sap_systems != ''
GROUP BY sap_systems
ORDER BY COUNT(*) DESC
LIMIT 10;
```

### Test Search Functionality
```sql
-- Test full-text search
SELECT * FROM search_sap_iflow_chunks('groovy script invoice', 5);

-- Search by component type
SELECT chunk_id, instruction, component_type
FROM sap_iflow_chunks
WHERE component_type = 'groovy_script'
LIMIT 5;

-- Search by SAP system
SELECT chunk_id, instruction, sap_systems
FROM sap_iflow_chunks
WHERE sap_systems LIKE '%S4HANA%'
LIMIT 5;

-- Search by technology
SELECT chunk_id, instruction, technologies
FROM sap_iflow_chunks
WHERE technologies LIKE '%GROOVY%'
LIMIT 5;
```

## Data Structure:
- **chunk_id**: Unique identifier (sap_iflow_000001, etc.)
- **chunk_text**: Combined text for search/embedding
- **instruction**: Original instruction text
- **input_text**: Context/input text
- **output**: Generated output (truncated for TSV)
- **component_type**: groovy_script, xml_config, properties, bpmn
- **sap_systems**: S4HANA, SAP_Cloud, SAP_CPI, etc.
- **technologies**: HTTP, XML, GROOVY, SOAP, etc.
- **complexity_score**: 1-4 complexity rating
- **metadata_json**: Full metadata as JSON
- **Boolean flags**: has_code, has_xml, is_configuration, etc.

## Adding Vector Embeddings Later:

If you want to add embeddings for semantic search:

1. **Add embedding column**:
```sql
-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Add embedding column (choose dimensions based on your model)
ALTER TABLE sap_iflow_chunks
ADD COLUMN embedding VECTOR(1536);  -- For OpenAI ada-002

-- Create vector index
CREATE INDEX ON sap_iflow_chunks
USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100);
```

2. **Generate embeddings** using:
   - OpenAI API (text-embedding-ada-002)
   - Hugging Face sentence-transformers
   - Cohere embeddings
   - Google embeddings

3. **Update records** with embeddings:
```sql
UPDATE sap_iflow_chunks
SET embedding = '[your_embedding_vector]'
WHERE chunk_id = 'sap_iflow_000001';
```

## Next Steps:
1. Upload your data using one of the methods above
2. Test the search functionality
3. Optionally add vector embeddings for semantic search
4. Build your RAG application on top of this data

Your SAP iFlow knowledge base is ready for upload!