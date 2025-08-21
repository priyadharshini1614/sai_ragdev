"""
Convert TSV to CSV for Supabase upload
"""

import csv
import json

def convert_tsv_to_csv():
    """Convert TSV to CSV format"""
    
    print("Converting TSV to CSV...")
    
    with open('sap_iflow_embeddings_output.tsv', 'r', encoding='utf-8') as tsv_file:
        with open('sap_iflow_embeddings.csv', 'w', newline='', encoding='utf-8') as csv_file:
            
            tsv_reader = csv.DictReader(tsv_file, delimiter='\t')
            
            # CSV headers
            fieldnames = ['chunk_id', 'chunk_text', 'instruction', 'component_type', 'sap_systems', 'technologies', 'embedding']
            csv_writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            csv_writer.writeheader()
            
            count = 0
            for row in tsv_reader:
                try:
                    # Parse embedding
                    embedding = json.loads(row['embedding_vector'])
                    
                    if len(embedding) == 1536:
                        csv_row = {
                            'chunk_id': row['chunk_id'],
                            'chunk_text': row['chunk_text'][:1000],  # Truncate for CSV
                            'instruction': (row['instruction'] or '')[:500],
                            'component_type': row['component_type'] or '',
                            'sap_systems': row['sap_systems'] or '',
                            'technologies': row['technologies'] or '',
                            'embedding': json.dumps(embedding)  # Keep as JSON string
                        }
                        csv_writer.writerow(csv_row)
                        count += 1
                        
                        if count % 50 == 0:
                            print(f"Converted {count} rows...")
                            
                except Exception as e:
                    print(f"Skipping row: {e}")
                    continue
            
            print(f"✅ Converted {count} rows to CSV")
            print("✅ File saved: sap_iflow_embeddings.csv")

if __name__ == "__main__":
    convert_tsv_to_csv()
