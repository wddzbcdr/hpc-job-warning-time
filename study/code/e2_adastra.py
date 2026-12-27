"""Metadata columns of the public Adastra job file (Zenodo 21834931), read with HTTP ranges; the power series are not fetched."""
import sys, io, pyarrow.parquet as pq, pyarrow as pa; sys.path.insert(0,'/tmp/replay/scripts'); from rzip import R
f=pa.PythonFile(io.BufferedReader(R("https://zenodo.org/api/records/21834931/files/AdastaJobsMix_90days.parquet/content",int(sys.argv[1])),1<<20),mode='r'); p=pq.ParquetFile(f); print(p.metadata.num_rows,p.metadata.num_row_groups); print([ (c.name,str(c.type))[:2] for c in p.schema_arrow][:60])
C=['end_time','job_id','job_state','nodes','num_nodes_alloc','num_cores_alloc','partition','run_time','shared','start_time','state_reason','submit_time','time_limit','num_gpus_alloc','user_id','derived_ec']
p.read(columns=C).to_pandas().to_parquet('/tmp/dl/adastra/meta.parquet')
